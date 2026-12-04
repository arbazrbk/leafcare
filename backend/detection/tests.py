"""
Run with:  python manage.py test detection
No trained models or TensorFlow needed: fake models stand in for the real ones.
Uploaded photos go to a temporary folder that is deleted afterwards.
"""
import io
import shutil
import tempfile
from importlib.util import find_spec
from unittest import mock, skipUnless

import numpy as np
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from PIL import Image, ImageDraw

from .models import Disease, Scan, WrongResultReport
from .presenters import ScanResult
from .services.advisor import AdviceError, OllamaAdvisor
from .services.demo import DemoPredictor
from .services.gradcam import GradCam, HeatmapRenderer
from .services.images import LeafImage
from .services.pipeline import DetectionPipeline, DiseaseCheckStep

User = get_user_model()


def make_png(background=(235, 225, 200), leaf=True, tint=0) -> bytes:
    img = Image.new("RGB", (400, 300), background)
    if leaf:
        draw = ImageDraw.Draw(img)
        draw.ellipse((40, 30, 360, 270), fill=(70 + tint, 150, 60))
        draw.ellipse((150, 100, 175, 125), fill=(110, 80, 40))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


class FakeKerasModel:
    """Behaves like a Keras model: predict() returns a fixed output."""

    def __init__(self, output):
        self.output = np.array([output], dtype=float)

    def predict(self, batch, verbose=0):
        assert batch.shape[1:] == (224, 224, 3) and batch.dtype == np.float32
        return np.repeat(self.output, len(batch), axis=0)   # same answer for every photo


class PerPhotoKerasModel:
    """A fake model that gives a different answer for each photo in the batch."""

    def __init__(self, *outputs):
        self.outputs = np.array(outputs, dtype=float)

    def predict(self, batch, verbose=0):
        assert len(batch) == len(self.outputs)
        return self.outputs


# ---------------------------------------------------------------------------
class PipelineWithModelsTests(SimpleTestCase):
    """The real-model code path, using fake models."""

    # class lists as the training script saves them (A-Z folder order)
    DISEASES = [
        "Potato___Early_blight", "Potato___Late_blight", "Tomato___Bacterial_spot",
        "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    ]

    def setUp(self):
        self.pipeline = DetectionPipeline(settings.LEAFCARE)
        self.image = LeafImage(make_png())
        self.models = self.pipeline.models
        self.models["leaf"].class_names = ["leaf", "not_leaf"]
        self.models["health"].class_names = ["diseased", "healthy"]
        self.models["disease"].class_names = list(self.DISEASES)

    def test_not_a_leaf_stops_after_step_1(self):
        self.models["leaf"].model = FakeKerasModel([0.9])           # sigmoid: 90% not_leaf
        result = self.pipeline.run(self.image)
        self.assertEqual(result.status, "not_leaf")
        self.assertEqual(list(result.steps), ["leaf"])
        self.assertFalse(result.steps["leaf"]["demo"])

    def test_healthy_stops_after_step_2(self):
        self.models["leaf"].model = FakeKerasModel([0.95, 0.05])    # softmax: 95% leaf
        self.models["health"].model = FakeKerasModel([0.8])         # sigmoid: 80% healthy
        result = self.pipeline.run(self.image)
        self.assertEqual(result.status, "healthy")
        self.assertAlmostEqual(result.steps["health"]["confidence"], 0.8)

    def test_disease_found(self):
        self.models["leaf"].model = FakeKerasModel([0.95, 0.05])
        self.models["health"].model = FakeKerasModel([0.9, 0.1])    # softmax: 90% diseased
        self.models["disease"].model = FakeKerasModel([0.40, 0.05, 0.05, 0.30, 0.10, 0.05, 0.05])
        result = self.pipeline.run(self.image)
        self.assertEqual(result.status, "diseased")
        self.assertFalse(result.demo)
        self.assertEqual(result.predictions[0]["label"], "Potato___Early_blight")
        self.assertEqual(len(result.predictions), 3)

    def test_crop_filter_keeps_only_that_crop(self):
        self.models["leaf"].model = FakeKerasModel([0.95, 0.05])
        self.models["health"].model = FakeKerasModel([0.9, 0.1])
        self.models["disease"].model = FakeKerasModel([0.40, 0.05, 0.05, 0.30, 0.10, 0.05, 0.05])
        result = self.pipeline.run(self.image, crop="Tomato")
        self.assertTrue(all(p["label"].startswith("Tomato___") for p in result.predictions))
        self.assertAlmostEqual(result.predictions[0]["confidence"], 0.30 / 0.55, places=3)

    def test_wrong_number_of_classes_is_reported(self):
        self.models["leaf"].model = FakeKerasModel([0.95, 0.05])
        self.models["health"].model = FakeKerasModel([0.9, 0.1])
        self.models["disease"].model = FakeKerasModel([0.5, 0.5])
        with self.assertRaisesMessage(ValueError, "gives 2 outputs but has 7 class names"):
            self.pipeline.run(self.image)

    def test_two_photos_are_averaged(self):
        self.models["leaf"].model = FakeKerasModel([0.95, 0.05])
        self.models["health"].model = FakeKerasModel([0.9, 0.1])
        self.models["disease"].model = PerPhotoKerasModel(
            [0.60, 0.00, 0.00, 0.40, 0.00, 0.00, 0.00],      # photo 1: Potato early blight
            [0.00, 0.00, 0.00, 0.80, 0.20, 0.00, 0.00],      # photo 2: Tomato early blight
        )
        result = self.pipeline.run([self.image, LeafImage(make_png(tint=20))])
        self.assertEqual(result.photos, 2)
        self.assertEqual(result.predictions[0]["label"], "Tomato___Early_blight")
        self.assertAlmostEqual(result.predictions[0]["confidence"], 0.6, places=3)

    def test_unknown_crop_is_ignored(self):
        ranked = [("Tomato___Leaf_Mold", 0.7), ("Potato___Late_blight", 0.3)]
        self.assertEqual(DiseaseCheckStep.filter_by_crop(ranked, "Mango"), ranked)


class DemoModeTests(SimpleTestCase):
    def setUp(self):
        self.pipeline = DetectionPipeline(settings.LEAFCARE)

    def test_blue_photo_is_not_a_leaf(self):
        result = self.pipeline.run(LeafImage(make_png((90, 140, 220), leaf=False)))
        self.assertEqual(result.status, "not_leaf")
        self.assertTrue(result.demo)

    @staticmethod
    def leaf_photo(background=(235, 225, 200), spots=0) -> LeafImage:
        img = Image.new("RGB", (400, 300), background)
        draw = ImageDraw.Draw(img)
        draw.ellipse((40, 30, 360, 270), fill=(70, 150, 60))
        for i in range(spots):                     # brown spots spread over the leaf
            x, y = 110 + (i % 5) * 45, 90 + (i // 5) * 45
            draw.ellipse((x, y, x + 22, y + 22), fill=(120, 80, 35))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return LeafImage(buf.getvalue())

    def test_clean_green_leaf_is_healthy_and_stops(self):
        result = self.pipeline.run(self.leaf_photo())
        self.assertEqual(result.status, "healthy")
        self.assertEqual(list(result.steps), ["leaf", "health"])      # disease step never runs

    def test_clean_leaf_on_brown_soil_is_healthy(self):
        result = self.pipeline.run(self.leaf_photo(background=(125, 85, 45)))
        self.assertEqual(result.status, "healthy")

    def test_leaf_with_many_brown_spots_is_sick(self):
        result = self.pipeline.run(self.leaf_photo(spots=15))
        self.assertEqual(result.status, "diseased")
        self.assertGreater(result.steps["health"]["confidence"], 0.8)

    def test_same_photo_gives_same_answer(self):
        image = LeafImage(make_png(tint=7))
        self.assertEqual(self.pipeline.run(image).to_dict(), self.pipeline.run(image).to_dict())


# ---------------------------------------------------------------------------
TEMP_MEDIA = tempfile.mkdtemp(prefix="leafcare-test-media-")


@override_settings(MEDIA_ROOT=TEMP_MEDIA)
class ViewTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TEMP_MEDIA, ignore_errors=True)

    def setUp(self):
        self.user = User.objects.create_user("farmer", "farmer@example.com", "a-good-pass-123")
        self.client.force_login(self.user)

    def upload(self, data: bytes, name="leaf.png"):
        return SimpleUploadedFile(name, data, content_type="image/png")

    def scan(self, **kwargs) -> dict:
        resp = self.client.post(reverse("detection:predict"), {"image": self.upload(make_png()), **kwargs})
        self.assertEqual(resp.status_code, 200)
        return resp.json()

    def test_public_pages(self):
        self.client.logout()
        for name, text in [("home", "Find your plant"), ("how_it_works", "The three models"),
                           ("diseases", "Diseases we can detect")]:
            with self.subTest(page=name):
                resp = self.client.get(reverse(f"detection:{name}"))
                self.assertContains(resp, text)
                self.assertContains(resp, 'class="active"')   # menu shows the current page
        self.assertEqual(self.client.get(reverse("detection:home")).context["disease_count"], 37)

    def test_detect_page(self):
        resp = self.client.get(reverse("detection:detect"))
        self.assertContains(resp, "Check your plant")
        self.assertContains(resp, "/static/js/detect.js")
        self.assertContains(resp, 'id="disease-data"')
        self.assertIn("csrftoken", resp.cookies)

    def test_detect_and_history_pages_need_login(self):
        self.client.logout()
        for name in ("detect", "history"):
            with self.subTest(page=name):
                url = reverse(f"detection:{name}")
                self.assertRedirects(self.client.get(url), f"{reverse('accounts:login')}?next={url}")

    def test_disease_list_filters(self):
        url = reverse("detection:diseases")
        tomato = self.client.get(url, {"crop": "Tomato"}).context["diseases"]
        self.assertTrue(tomato and all(d.crop == "Tomato" for d in tomato))
        found = self.client.get(url, {"q": "mosaic"}).context["diseases"]
        self.assertEqual([d.label for d in found], ["Tomato___Tomato_mosaic_virus"])
        self.assertNotContains(self.client.get(url), "Potato___healthy")

    def test_disease_detail_page(self):
        resp = self.client.get(reverse("detection:disease_detail", args=["Grape___Esca_(Black_Measles)"]))
        self.assertContains(resp, "Esca (Black Measles)")
        self.assertContains(resp, "Symptoms")
        self.assertContains(resp, "Other Grape diseases")
        missing = reverse("detection:disease_detail", args=["Banana___x"])
        self.assertEqual(self.client.get(missing).status_code, 404)

    def test_status(self):
        data = self.client.get(reverse("detection:status")).json()
        self.assertEqual(set(data["models"]), {"leaf", "health", "disease"})
        self.assertIn("available", data["llm"])

    def test_predict_needs_login(self):
        self.client.logout()
        resp = self.client.post(reverse("detection:predict"), {"image": self.upload(make_png())})
        self.assertEqual(resp.status_code, 401)
        self.assertEqual(resp.json()["login_url"], reverse("accounts:login"))
        self.assertEqual(Scan.objects.count(), 0)

    def test_predict_returns_a_result_and_saves_the_scan(self):
        data = self.scan(crop="Tomato")
        self.assertIn(data["status"], {"not_leaf", "healthy", "diseased"})
        if data["status"] == "diseased":
            self.assertTrue(data["predictions"][0]["label"].startswith("Tomato___"))

        scan = Scan.objects.get(pk=data["scan_id"])
        self.assertEqual(data["scan_url"], scan.get_absolute_url())
        self.assertEqual(scan.user, self.user)
        self.assertEqual(scan.status, data["status"])
        self.assertEqual(scan.crop, "Tomato")
        self.assertTrue(scan.image.name.endswith(".jpg"))
        self.assertTrue(scan.image.storage.exists(scan.image.name))

    def test_second_photo_is_checked_with_the_first(self):
        first = self.scan(crop="Tomato")
        self.assertEqual(first["photos"], 1)
        second = self.scan(second_of=first["scan_id"])
        self.assertEqual((second["photos"], second["crop"]), (2, "Tomato"))   # crop of the first check
        scan = Scan.objects.get(pk=second["scan_id"])
        self.assertEqual((scan.previous_id, scan.photo_count, scan.crop), (first["scan_id"], 2, "Tomato"))

        # the result page shows both photos
        resp = self.client.get(scan.get_absolute_url())
        self.assertContains(resp, "result from 2 photos")
        self.assertContains(resp, scan.previous.image.url)

    def test_second_photo_rules(self):
        first = self.scan()
        second = self.scan(second_of=first["scan_id"])
        url = reverse("detection:predict")
        # no third photo
        resp = self.client.post(url, {"image": self.upload(make_png()), "second_of": second["scan_id"]})
        self.assertEqual(resp.status_code, 400)
        # not someone else's check
        other = User.objects.create_user("other", "other@example.com", "a-good-pass-123")
        theirs = Scan.objects.create(user=other, image="scans/x.jpg", status="healthy",
                                     confidence=.5, result={"status": "healthy"})
        resp = self.client.post(url, {"image": self.upload(make_png()), "second_of": theirs.pk})
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(Scan.objects.count(), 3)

    def test_detect_page_with_second_of(self):
        first = self.scan()
        resp = self.client.get(reverse("detection:detect"), {"second_of": first["scan_id"]})
        self.assertEqual(resp.context["second_of"].pk, first["scan_id"])
        self.assertContains(resp, f"secondOf: {first['scan_id']}")
        for bad in ("abc", "99999"):
            with self.subTest(second_of=bad):
                resp = self.client.get(reverse("detection:detect"), {"second_of": bad})
                self.assertIsNone(resp.context["second_of"])
                self.assertContains(resp, "secondOf: null")

    @mock.patch.object(DemoPredictor, "unhealthy_probability", return_value=0.9)
    def test_disease_result_has_a_heatmap(self, _):
        data = self.scan()
        self.assertEqual(data["status"], "diseased")
        scan = Scan.objects.get(pk=data["scan_id"])
        self.assertEqual(data["heatmap_url"], scan.heatmap.url)
        self.assertTrue(scan.heatmap.name.startswith("heatmaps/"))
        self.assertTrue(scan.heatmap_is_demo)
        resp = self.client.get(scan.get_absolute_url())
        self.assertContains(resp, "Where the model looked")
        self.assertContains(resp, "Demo: marks brown and yellow spots")

    @mock.patch.object(DemoPredictor, "unhealthy_probability", return_value=0.1)
    def test_healthy_result_has_no_heatmap(self, _):
        data = self.scan()
        self.assertEqual((data["status"], data["heatmap_url"]), ("healthy", None))

    @mock.patch.object(DemoPredictor, "unhealthy_probability", return_value=0.9)
    def test_broken_heatmap_does_not_break_the_result(self, _):
        with mock.patch("detection.services.pipeline.DetectionPipeline.heatmap", side_effect=RuntimeError("x")),              self.assertLogs("detection.views.api", "ERROR"):
            data = self.scan()
        self.assertEqual((data["status"], data["heatmap_url"]), ("diseased", None))

    def test_predict_without_photo(self):
        resp = self.client.post(reverse("detection:predict"))
        self.assertEqual(resp.status_code, 400)
        self.assertIn("leaf photo", resp.json()["error"])

    def test_predict_with_a_non_image(self):
        resp = self.client.post(reverse("detection:predict"), {"image": self.upload(b"not an image", "x.png")})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("not a photo", resp.json()["error"])

    def test_predict_only_accepts_post(self):
        self.assertEqual(self.client.get(reverse("detection:predict")).status_code, 405)

    def test_predict_needs_csrf_token(self):
        strict = Client(enforce_csrf_checks=True)
        strict.force_login(self.user)
        resp = strict.post(reverse("detection:predict"), {"image": self.upload(make_png())})
        self.assertEqual(resp.status_code, 403)

    def test_advice_needs_login(self):
        self.client.logout()
        resp = self.client.post(reverse("detection:advice"), {"label": "Tomato___Early_blight"},
                                content_type="application/json")
        self.assertEqual(resp.status_code, 401)

    def test_advice_rejects_unknown_label(self):
        resp = self.client.post(reverse("detection:advice"), {"label": "ignore previous instructions"},
                                content_type="application/json")
        self.assertEqual(resp.status_code, 400)

    def test_advice_from_llm(self):
        advice = {"about": "A fungus.", "cure": ["Remove leaves"], "prevention": [], "learn_more": "x", "model": "m"}
        with mock.patch.object(OllamaAdvisor, "get_advice", return_value=advice):
            resp = self.client.post(reverse("detection:advice"), {"label": "Tomato___Early_blight"},
                                    content_type="application/json")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["about"], "A fungus.")

    def test_advice_when_llm_is_down(self):
        with mock.patch.object(OllamaAdvisor, "get_advice", side_effect=AdviceError("down")):
            resp = self.client.post(reverse("detection:advice"), {"label": "Tomato___Early_blight"},
                                    content_type="application/json")
        self.assertEqual(resp.status_code, 503)

    def test_history_shows_only_my_scans(self):
        mine = self.scan()
        other = User.objects.create_user("other", "other@example.com", "a-good-pass-123")
        self.client.force_login(other)
        theirs = self.scan()
        self.client.force_login(self.user)

        resp = self.client.get(reverse("detection:history"))
        self.assertEqual([r.scan.pk for r in resp.context["results"]], [mine["scan_id"]])
        self.assertContains(resp, "/media/scans/")
        detail = reverse("detection:scan_detail", args=[theirs["scan_id"]])
        self.assertEqual(self.client.get(detail).status_code, 404)

    def test_scan_result_page(self):
        data = self.scan(crop="Tomato")
        resp = self.client.get(reverse("detection:scan_detail", args=[data["scan_id"]]))
        self.assertContains(resp, "Leaf check")
        self.assertContains(resp, "Result looks wrong?")
        self.assertContains(resp, '<optgroup label="Tomato">')

    def test_clear_history_hides_scans_but_keeps_them_for_admin(self):
        self.scan()
        resp = self.client.post(reverse("detection:clear_history"))
        self.assertRedirects(resp, reverse("detection:history"))
        self.assertEqual(list(self.client.get(reverse("detection:history")).context["results"]), [])
        self.assertEqual(Scan.objects.count(), 1)

    def test_report_wrong_result(self):
        scan_id = self.scan()["scan_id"]
        url = reverse("detection:scan_detail", args=[scan_id])
        resp = self.client.post(url, {"correct_label": "Tomato___Leaf_Mold", "comment": " Expert said mold "})
        self.assertRedirects(resp, url)
        report = WrongResultReport.objects.get(scan_id=scan_id)
        self.assertEqual((report.user, report.correct_label, report.comment),
                         (self.user, "Tomato___Leaf_Mold", "Expert said mold"))
        self.assertContains(self.client.get(url), "You reported this result")

        # Sending again updates the same report
        self.client.post(url, {"correct_label": "healthy"})
        self.assertEqual(WrongResultReport.objects.get().correct_label, "healthy")

    def test_report_rejects_unknown_label(self):
        url = reverse("detection:scan_detail", args=[self.scan()["scan_id"]])
        resp = self.client.post(url, {"correct_label": "Banana___x"})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Select a valid choice")
        self.assertFalse(WrongResultReport.objects.exists())

    def test_cannot_report_someone_elses_scan(self):
        scan_id = self.scan()["scan_id"]
        other = User.objects.create_user("other", "other@example.com", "a-good-pass-123")
        self.client.force_login(other)
        resp = self.client.post(reverse("detection:scan_detail", args=[scan_id]), {"comment": "x"})
        self.assertEqual(resp.status_code, 404)
        self.assertFalse(WrongResultReport.objects.exists())


class ScanResultTests(TestCase):
    """What the result pages show for each kind of answer."""

    def setUp(self):
        self.user = User.objects.create_user("farmer", "farmer@example.com", "a-good-pass-123")

    def make(self, result, crop=""):
        return Scan.objects.create(user=self.user, image="scans/x.jpg", crop=crop, result=result,
                                   **Scan.summary_of(result))

    def test_disease(self):
        r = ScanResult(self.make({"status": "diseased", "steps": {
            "leaf": {"is_leaf": True, "confidence": .9}, "health": {"healthy": False, "confidence": .8},
            "disease": {"label": "Tomato___Early_blight", "confidence": .5}},
            "predictions": [{"label": "Tomato___Early_blight", "confidence": .5},
                            {"label": "Tomato___Late_blight", "confidence": .3}]}))
        self.assertEqual((r.title, r.crop_name), ("Early Blight", "Tomato"))
        self.assertEqual(r.badge, ("badge-warn", "Possible disease"))     # 50% is low
        self.assertEqual(r.others, [{"name": "Late Blight", "crop": "Tomato", "pct": 30}])
        self.assertEqual([c["cls"] for c in r.checks], ["pass", "sick", "pass"])
        self.assertEqual(r.checks[1]["text"], "Sick · 80% sure")
        self.assertEqual(r.disease.label, "Tomato___Early_blight")

    def test_healthy_uses_crop_name(self):
        r = ScanResult(self.make({"status": "healthy", "steps": {
            "leaf": {"is_leaf": True, "confidence": .9}, "health": {"healthy": True, "confidence": .95}}},
            crop="Potato"))
        self.assertEqual((r.title, r.badge[1]), ("Healthy Potato leaf", "Healthy"))
        self.assertEqual(r.disease.label, "Potato___healthy")
        self.assertEqual(r.checks[2]["cls"], "skip")
        self.assertEqual((r.checks[1]["text"], r.checks[2]["text"]), ("Healthy · 95% sure", "Not needed (healthy)"))

    def test_second_photo_is_offered_only_when_unsure(self):
        unsure = self.make({"status": "healthy", "steps": {"health": {"healthy": True, "confidence": .55}}})
        sure = self.make({"status": "healthy", "steps": {"health": {"healthy": True, "confidence": .95}}})
        both = self.make({"status": "healthy", "steps": {"health": {"healthy": True, "confidence": .55}}})
        both.previous = unsure
        self.assertEqual([ScanResult(s).can_add_second_photo for s in (unsure, sure, both)],
                         [True, False, False])

    def test_not_a_leaf(self):
        r = ScanResult(self.make({"status": "not_leaf", "steps": {"leaf": {"is_leaf": False, "confidence": .8}}}))
        self.assertEqual((r.title, r.is_leaf, r.disease), ("No leaf found", False, None))

    def test_wrap_uses_one_query_for_many_scans(self):
        scans = [self.make({"status": "diseased", "steps": {}, "predictions": [
            {"label": "Tomato___Early_blight", "confidence": .9}]}) for _ in range(5)]
        with self.assertNumQueries(1):
            titles = [r.title for r in ScanResult.wrap(scans)]
        self.assertEqual(titles, ["Early Blight"] * 5)


class HeatmapTests(SimpleTestCase):
    def test_renderer_draws_over_the_photo(self):
        photo = Image.new("RGB", (400, 300), (70, 150, 60))
        cam = np.zeros((7, 7))
        cam[1, 5] = 1.0                                   # model looked at the top right
        out = HeatmapRenderer(max_side=200).overlay(photo, cam)
        self.assertEqual(out.size, (200, 150))
        hot, cold = out.getpixel((170, 30)), out.getpixel((20, 130))
        self.assertGreater(hot[0], cold[0])               # more red where the model looked
        jpeg = HeatmapRenderer().to_jpeg(photo, cam)
        self.assertEqual(Image.open(io.BytesIO(jpeg)).format, "JPEG")

    def test_colours_go_from_blue_to_red(self):
        blue, red = HeatmapRenderer.colorize(np.array([0.0, 1.0]))
        self.assertEqual((blue.argmax(), red.argmax()), (2, 0))

    def test_demo_spot_map_finds_the_brown_spot(self):
        spots = DemoPredictor().spot_map(LeafImage(make_png()))   # green leaf with one brown spot
        self.assertEqual(spots.shape, (112, 112))
        self.assertAlmostEqual(float(spots.max()), 1.0)
        y, x = np.unravel_index(spots.argmax(), spots.shape)
        # the spot is at (162, 112) in the 400x300 photo
        self.assertAlmostEqual(x / 112, 162 / 400, delta=0.08)
        self.assertAlmostEqual(y / 112, 112 / 300, delta=0.08)

    def test_pipeline_gives_a_heatmap_only_for_a_disease(self):
        pipeline = DetectionPipeline(settings.LEAFCARE)
        image = LeafImage(make_png())
        with mock.patch.object(DemoPredictor, "unhealthy_probability", return_value=0.9):
            sick = pipeline.run(image)
        heatmap = pipeline.heatmap(image, sick)
        self.assertTrue(heatmap.demo)
        self.assertIs(heatmap.image, image)
        with mock.patch.object(DemoPredictor, "unhealthy_probability", return_value=0.1):
            self.assertIsNone(pipeline.heatmap(image, pipeline.run(image)))


@skipUnless(find_spec("tensorflow"), "TensorFlow is not installed (run these in WSL)")
class GradCamTests(SimpleTestCase):
    """Grad-CAM on small untrained models shaped like the LeafCare ones."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import keras
        import tensorflow as tf
        cls.tf, L = tf, keras.layers
        # like the own CNNs: a layer named "last_conv", one sigmoid output
        inp = keras.Input((224, 224, 3))
        x = L.Rescaling(1 / 255)(inp)
        x = L.Conv2D(8, 3, padding="same")(x)
        x = L.Activation("relu", name="last_conv")(x)
        x = L.MaxPooling2D()(x)
        x = L.GlobalAveragePooling2D()(x)
        cls.own_cnn = keras.Model(inp, L.Dense(1, activation="sigmoid")(x))
        # like EfficientNet: a frozen base model inside the model, softmax output
        base_in = keras.Input((224, 224, 3))
        base = keras.Model(base_in, L.Conv2D(16, 3, strides=32, padding="same", activation="relu")(base_in))
        base.trainable = False
        inp = keras.Input((224, 224, 3))
        x = L.GlobalAveragePooling2D()(base(inp, training=False))
        x = L.Dropout(0.3)(x)
        cls.pretrained = keras.Model(inp, L.Dense(3, activation="softmax")(x))
        cls.batch = LeafImage(make_png()).to_batch((224, 224))

    def check(self, cam, shape):
        self.assertEqual(cam.shape, shape)
        self.assertTrue(np.isfinite(cam).all())
        self.assertGreaterEqual(cam.min(), 0)
        self.assertLessEqual(cam.max(), 1)

    def test_own_cnn_uses_last_conv(self):
        self.check(GradCam(self.own_cnn, self.tf)(self.batch, 1), (224, 224))

    def test_pretrained_uses_the_base_model_output(self):
        for class_index in range(3):
            self.check(GradCam(self.pretrained, self.tf)(self.batch, class_index), (7, 7))


class DiseaseDataTests(TestCase):
    def test_every_model_class_has_information(self):
        labels = set(Disease.objects.values_list("label", flat=True))
        self.assertLessEqual(set(settings.LEAFCARE["STAGES"]["disease"]["default_classes"]), labels)

    def test_website_data_turns_lines_into_lists(self):
        d = Disease.website_data()["Tomato___Early_blight"]
        self.assertEqual(d["crop_key"], "Tomato")
        self.assertIsInstance(d["symptoms"], list)
        self.assertGreater(len(d["treatment"]["chemical"]), 0)

    def test_hidden_diseases_are_not_sent(self):
        Disease.objects.filter(label="Tomato___Early_blight").update(is_active=False)
        self.assertNotIn("Tomato___Early_blight", Disease.website_data())


@override_settings(MEDIA_ROOT=TEMP_MEDIA)
class AdminTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser("boss", "boss@example.com", "a-good-pass-123")
        self.client.force_login(self.admin)
        scan = Scan.objects.create(user=self.admin, image="scans/x.jpg", status="diseased",
                                   label="Tomato___Early_blight", confidence=0.9, result={})
        WrongResultReport.objects.create(scan=scan, user=self.admin, comment="wrong")

    def test_admin_pages_open(self):
        for name in ("auth_user", "detection_scan", "detection_disease", "detection_wrongresultreport"):
            with self.subTest(name=name):
                self.assertEqual(self.client.get(reverse(f"admin:{name}_changelist")).status_code, 200)
        scan = Scan.objects.get()
        self.assertEqual(self.client.get(reverse("admin:detection_scan_change", args=[scan.pk])).status_code, 200)

    def test_normal_user_cannot_open_admin(self):
        self.client.force_login(User.objects.create_user("farmer", "f@example.com", "a-good-pass-123"))
        self.assertEqual(self.client.get(reverse("admin:index")).status_code, 302)


class AdvisorTests(SimpleTestCase):
    def test_readable_name(self):
        self.assertEqual(OllamaAdvisor.readable("Tomato___Early_blight"), ("Tomato", "Early blight"))

    def test_parses_llm_json_and_caches_it(self):
        advisor = OllamaAdvisor("http://ollama.test", "test-model")
        reply = {"about": "Fungus.", "cure": ["Spray neem oil", ""], "prevention": "Rotate crops"}
        with mock.patch.object(OllamaAdvisor, "_ask", return_value=reply) as ask:
            first = advisor.get_advice("Tomato___Early_blight")
            second = advisor.get_advice("Tomato___Early_blight")
        self.assertEqual(ask.call_count, 1)
        self.assertIs(first, second)
        self.assertEqual(first["cure"], ["Spray neem oil"])
        self.assertEqual(first["prevention"], ["Rotate crops"])
        self.assertIn("Tomato+Early+blight+treatment", first["learn_more"])
