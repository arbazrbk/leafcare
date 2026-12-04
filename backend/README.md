# LeafCare – Django backend

The website, user accounts, database and admin panel.

## Run it (first time)

From the project folder (`ai-finalproject`):

```bash
cd backend
../.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
../.venv/Scripts/python.exe manage.py migrate                    # makes the tables + loads 37 diseases
../.venv/Scripts/python.exe manage.py createsuperuser            # your admin account
../.venv/Scripts/python.exe manage.py runserver
```

Open http://127.0.0.1:8000/ for the website and http://127.0.0.1:8000/admin/ for the admin panel.

Without the trained `.keras` files in `ml_models/` the 3 CNN steps run in **demo mode**, and every
result says so in a yellow banner. Demo mode uses simple colour rules (`detection/services/demo.py`):
green pixels = leaf; brown / yellow spots inside the leaf = sick (a clean green leaf stops at
"Healthy"); the disease name is a random guess.
With the real models, run the server inside WSL (TensorFlow is blocked on this Windows laptop).

## Pages

Every part of the website has its own page (class-based views in `detection/views/`):

| Page | URL | Login | View | Template |
|---|---|---|---|---|
| Home | `/` | no | `pages.HomeView` | `pages/home.html` |
| Check a photo | `/detect/` (`?second_of=<id>` adds a 2nd photo) | yes | `pages.DetectView` | `detection/detect.html` + `static/js/detect.js` |
| How it works | `/how-it-works/` | no | `pages.HowItWorksView` | `pages/how_it_works.html` |
| Disease library | `/diseases/` (`?crop=Tomato`, `?q=blight`) | no | `diseases.DiseaseListView` | `diseases/list.html` |
| One disease | `/diseases/<label>/` | no | `diseases.DiseaseDetailView` | `diseases/detail.html` |
| Your history | `/history/` | yes | `history.HistoryView` | `history/list.html` |
| One result + "Result looks wrong?" | `/history/<id>/` | yes (own scans only) | `history.ScanDetailView` | `history/detail.html` |
| Feedback | `/feedback/` | yes | `feedback.views.FeedbackView` | `feedback/feedback.html` |
| Log in / Sign up | `/accounts/login/`, `/accounts/signup/` | – | `accounts.views` | `accounts/*.html` |
| Profile (edit name/email, stats) | `/accounts/profile/` | yes | `accounts.views.ProfileView` | `accounts/profile.html` |
| Change password / delete account | `/accounts/password/`, `/accounts/delete/` | yes | `accounts.views` | `accounts/*.html` |
| Forgot password (email link) | `/accounts/password-reset/` | – | `accounts.views.PasswordReset*View` | `accounts/password_reset*.html` |
| Admin panel | `/admin/` | staff only | Django admin | `admin/base_site.html` |

After logging in the user goes straight to `/detect/`.

Sign up asks for username, email and password. Log in works with the username **or** the email.

**Forgot password:** until an email account is set up, the reset email is NOT sent; it is printed
(with the full link) in the terminal where `runserver` runs. To send real emails with Gmail:

1. Turn on 2-Step Verification for the Gmail account, then make an app password at
   https://myaccount.google.com/apppasswords (16 letters).
2. Copy `backend/.env.example` to `backend/.env` and fill in the Gmail address and the app password.
   Never share or upload `.env`.
3. Restart the server, then test: `python manage.py sendtestemail you@gmail.com`.

The email has a designed HTML version with a "Reset password" button
(`templates/accounts/emails/password_reset.html`) and a plain text version for old mail apps
(`password_reset.txt`). `sendtestemail` only checks the email account; it has no reset link.

**Emails in the admin panel** (`/admin/accounts/emaillog/`): every email the site sends is saved in the
`EmailLog` table with its status: ✔ sent, 🖥 terminal only (no email account set up) or ✖ failed (with
the reason, for example a wrong app password). The top of the page shows whether Gmail is set up and has a
"Send test" form. In **Users**, tick users and choose the action "Send password reset email" to send them
the same link as "Forgot password"; the user list shows each user's last reset email. A failed email is
not shown to the person on the website (that would tell strangers which emails have an account), only here.

The link in the email points to the address the user opened the site on (for example
`http://127.0.0.1:8000/...`), so on a laptop-only setup it opens only on that laptop.

## Taking a photo with the camera

"Take photo" on the detect page opens a live camera pop-up (`LiveCamera` in `static/js/detect.js`).
The browser first asks the user to allow the camera. The user can take the photo, retake it, switch
between cameras (front / back) and then use it. The camera turns off when the pop-up closes.

Browsers allow a live camera only on `https://` or on `http://127.0.0.1` / `localhost`. When a phone
opens the site on another address (for example `http://192.168.x.x:8000`), "Take photo" opens the
phone's own camera app instead, which works too. If the user blocks the camera, the pop-up says how
to allow it, and "Choose photo" still works.

## Heatmap: where the model looked (Grad-CAM)

For a disease result the site draws a heatmap over the photo (`detection/services/gradcam.py`):
red and yellow = the parts of the photo that made the disease model choose its answer.

- `GradCam` takes the last convolution feature map of the model (the 7x7x1280 output of
  EfficientNetB0, or the layer named `last_conv` in our own CNNs), finds how much each channel
  raises the score of the chosen disease (gradients), and adds the channels up by that importance.
- `HeatmapRenderer` stretches the small map to the photo size and colours it (blue → red).
- It is saved with the scan (`media/heatmaps/`) and shown on the detect page, the result page and
  in the admin panel.
- In demo mode (no trained model) a colour rule marks brown and yellow spots instead, and the page
  says so. If the heatmap fails, the result is still shown without it.

## Low confidence: a second photo

When the answer is below 60% confidence, the result shows **"Add a second photo"**. The user takes
another photo of the same plant; both photos go through the 3 models together and the answers are
averaged (`DetectionPipeline.run([photo1, photo2])`). The new scan points to the first one
(`Scan.previous`), and its result page shows both photos. Only one extra photo per check.

## Apps

| App | What it does |
|---|---|
| `accounts` | sign up, log in, log out, profile, change / forgot password, delete account (class-based views), user list and email log in the admin (`EmailLog` table, `mailer.py`) |
| `detection` | the pages above, the 3-step CNN pipeline (`services/`), LLM advice, `presenters.ScanResult` (what a result page shows), and the database tables below |
| `feedback` | feedback page: 1-5 stars, topic, message; the admin can reply and the user sees the reply |

## Database tables (`detection/models.py`)

| Table | Filled by | In the admin panel |
|---|---|---|
| `Disease` | migration `0002_load_diseases` (from `detection/disease_data.py`) | edit the name, cause, symptoms, treatment, prevention; hide a disease from the website |
| `Scan` | every checked photo (photo in `media/scans/`, heatmap in `media/heatmaps/`) | photo, heatmap, user, result, confidence, demo or real model, first photo (if it is a 2nd photo) |
| `WrongResultReport` | "Result looks wrong?" button | mark as "model was wrong" / "model was right", add a note |
| `Feedback` (`feedback/models.py`) | feedback page | filter by stars/topic/status, write a reply (status turns "Read") |

The website reads the disease information from the database, so a change in the admin panel shows on
the site after a page reload. Editing `disease_data.py` later does **not** change saved rows.

When a user presses "Clear history", the scans are only hidden from them; the admin still sees them.

## JSON API (used by `static/js/detect.js`)

| Method | URL | Login | Answer |
|---|---|---|---|
| POST | `/predict` | yes | 3-step result + `scan_id`, `scan_url` (the saved result page), `heatmap_url`, `photos`; send `second_of=<scan id>` to check a 2nd photo with the first |
| POST | `/api/advice` | yes | LLM explanation and cure |
| GET | `/api/status` | no | which models are loaded, is the LLM running |

Without login these answer `401` with JSON; the page then sends the user to the login page.
History, clearing it and wrong-result reports are normal Django pages and forms.

## Tests

```bash
../.venv/Scripts/python.exe manage.py test accounts detection feedback
```

No TensorFlow needed: fake models stand in for the real ones. The 2 Grad-CAM tests that need
TensorFlow are skipped on Windows; run them inside WSL:

```bash
python manage.py test detection.tests.GradCamTests
```
