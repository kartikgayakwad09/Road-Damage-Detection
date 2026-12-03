# AI-Based Road Damage Detection Using Drone Images

## Free deployment
1. Extract this ZIP. Create a GitHub repository and upload all extracted files (including the .streamlit folder, if possible).
2. Go to https://share.streamlit.io/ and sign in with GitHub.
3. Create an app from the repository, select branch main and main file app.py.
4. In advanced settings select Python 3.11, then deploy.
5. Use the resulting streamlit.app URL. Free hosting can sleep and has memory/CPU limits.

For local use: install Python 3.11, FFmpeg (including ffprobe), run `pip install -r requirements.txt`, then `streamlit run app.py`.

The original trained model and repair database are retained. Video duration limit is 120 seconds; use 5 FPS for CPU hosting. Upload limit is 200 MB combined. Tracking counts are estimates. CAPTCHA is a basic session check, not authentication. Public GitHub repositories expose the code and model; only publish if you have permission. The app was syntax-checked but not tested on a live host.
