# AI Road Damage Detection V2.0

Upgrade of the uploaded Streamlit project. `best.pt` is the supplied `best_v2.pt` (renamed so the existing loader works). Original image, folder, ZIP, 120-second video, CSV, ZIP, repair recommendation and CAPTCHA demo features remain. No retraining required to install this app.

## Update your existing Streamlit website (same URL)
1. Download/extract the ZIP. Keep a backup of the existing GitHub repository and old weights.
2. In that same repository, replace `app.py`, `engine.py`, `best.pt`, `requirements.txt`, `packages.txt`, `README.md`; add `auth.py`, `reporting.py`, `.gitignore`, `gps_component/index.html`, and `.streamlit/config.toml` and `.streamlit/secrets.example.toml`. Upload files and folders, not the ZIP itself. The model is below GitHub's 25 MB browser upload limit.
3. Commit to the branch already deployed. Streamlit Community Cloud will normally redeploy/restart; use Manage app > Reboot if needed. Keep the existing app entry point `app.py`. Python 3.11 is recommended. If the original site used a different branch, update that branch instead.
4. For email OTP, configure the secrets below. No OTP configured means CAPTCHA demo mode, not authenticated access.
5. Open the existing HTTPS website on your phone, allow browser camera and location permissions, and test each mode. If a browser blocks GPS, enter coordinates manually. Live video may require a TURN relay.

## Local Windows test (VS Code, PowerShell)
Open the extracted folder. Use Python 3.11 and a clean environment, not an old Python 3.14 environment.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Install FFmpeg and FFprobe on PATH for video analysis (`winget install --id Gyan.FFmpeg -e`), then restart VS Code. Linux cloud installs these via packages.txt. Phone camera and GPS normally require HTTPS (localhost is an exception, plain HTTP over LAN usually fails). Use the hosted URL for mobile tests.

## Email OTP (optional)
Copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` locally, or paste the `[smtp]` section into the existing Streamlit app's Settings > Secrets. Use your SMTP provider's credentials. For Gmail, enable 2-step verification and create an app password if your account permits it; use that rather than your normal password. Some managed accounts disallow app passwords. Never commit real credentials. Optionally populate `allowed_emails` for restricted access. OTP expires after 5 minutes, five verification attempts, and sends are throttled in process. SMTP provider / hosting network may prevent email sending. No SMS OTP. CAPTCHA demo is not an identity check; configure OTP before any private deployment. Sessions are not persistent accounts. For production use a dedicated authentication provider and shared rate limiter.

## Features / usage
- Image: single, multi-file, folder or ZIP; optional SAHI tiled detection. 200 images maximum, 200 MB combined upload; ZIP uncompressed image limit 500 MB. Full resolution images may be memory-intensive. Start with one image.
- Video: max 120 seconds; selectable 5/10/15/30 FPS, 640/960/1280 inference resolution, BoT-SORT or ByteTrack. 5 FPS and 640 are recommended for free CPU hosting. Tracking IDs are not guaranteed unique defects. No audio in annotated output.
- Live: Start WebRTC, choose back camera, grant permissions, then capture latest analyzed frame to create a report. Back camera is a browser preference, not guaranteed. Stop live stream when not needed. If connection fails, use still photo fallback. STUN is default; optional `[turn]` secrets support relay credentials. A relay can require an external service and may have fees. Free hosting does not guarantee real-time performance.
- GPS: choose Phone GPS then click the location button; allow permission. Coordinates and reported accuracy are stored with the next inspection, not a continuous track or surveyed pothole location. Manual site coordinates are preferable for uploaded drone media. No external geocoding service is used. A Maps link is provided.
- Repair: enter total measured quantity, rate and crew productivity for each detected category; edit example rates and units, add mobilisation/setup. The estimated total uses quantity × rate and sequential crew hours = quantity / productivity + setup. No measured quantity can be inferred from uncalibrated images. Example rates are not verified market rates; estimates are incomplete until inputs are supplied. Account for actual depth, site requirements, curing and closures. Structural repairs need professional inspection.
- Reports: Generate Word report then download. Regenerate after editing estimates. Word contains the original/AI-annotated photo pairs for images, a captured live frame, or up to 12 selected video frame pairs. “After” is after detection, not repair. CSV and result ZIP downloads are retained. GPS and cost/time are included in Word. All inspection data is held in the browser session/server memory for processing; no persistent database. Avoid uploading private images to a public app.

## Accuracy and limitations
The new model detects only its trained classes. Tiny defects may still be missed, and low confidence settings can produce false positives. Tiling and larger inference sizes are optional; they do not guarantee better accuracy. Compare old and new models on the same held-out images/videos before claiming improvements. Free CPU hosting has memory/time limits. The source has been syntax checked and report/estimate functions smoke tested locally; actual Ultralytics inference, WebRTC, phone GPS, email delivery and Streamlit deployment require testing in your environment. Use only model/data you are authorised to publish.
