"""Fills the Disease table with the starting information from detection/disease_data.py."""
from django.db import migrations


def load(apps, schema_editor):
    from detection.disease_data import DISEASES

    Disease = apps.get_model("detection", "Disease")
    for d in DISEASES:
        Disease.objects.get_or_create(label=d["label"], defaults={
            "name": d["name"],
            "crop": d["crop"],
            "scientific_name": d["scientific"],
            "healthy": d["healthy"],
            "short": d["short"],
            "cause": d["cause"],
            "symptoms": "\n".join(d["symptoms"]),
            "organic_treatment": "\n".join(d["organic"]),
            "chemical_treatment": "\n".join(d["chemical"]),
            "prevention": "\n".join(d["prevention"]),
        })


def unload(apps, schema_editor):
    from detection.disease_data import DISEASES

    apps.get_model("detection", "Disease").objects.filter(label__in=[d["label"] for d in DISEASES]).delete()


class Migration(migrations.Migration):
    dependencies = [("detection", "0001_initial")]
    operations = [migrations.RunPython(load, unload)]
