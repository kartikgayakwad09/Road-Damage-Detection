import streamlit as st
st.set_page_config(page_title="AI Road Damage Detection", page_icon="🚧", layout="wide")
import time, secrets, tempfile, shutil
from pathlib import Path
from engine import generate_captcha, process_images, process_video, model, inference_lock

st.title('AI-Based Road Damage Detection Using Drone Images')
st.caption('B.Tech AIML Minor Project | YOLOv8 • OpenCV • ByteTrack')
if 'verified' not in st.session_state:
    st.session_state.verified = False
if not st.session_state.verified:
    if 'challenge' not in st.session_state:
        st.session_state.captcha, st.session_state.challenge = generate_captcha()
    st.subheader('CAPTCHA verification')
    st.image(st.session_state.captcha)
    with st.form('captcha_form', clear_on_submit=True):
        answer = st.text_input('Enter the five characters')
        verify = st.form_submit_button('Verify')
    if verify:
        c = st.session_state.challenge
        if time.time() < c['expires'] and secrets.compare_digest(answer.strip().upper().encode(), c['code'].encode()):
            st.session_state.verified = True
            st.rerun()
        st.session_state.captcha, st.session_state.challenge = generate_captcha()
        st.session_state.captcha_error = True
        st.rerun()
    if st.session_state.pop('captcha_error', False):
        st.error('Incorrect or expired CAPTCHA. Try again.')
    if st.button('Refresh CAPTCHA'):
        st.session_state.captcha, st.session_state.challenge = generate_captcha()
        st.rerun()
    st.stop()

st.success('Verification successful')
st.caption('Model classes: ' + ', '.join(model.names.values()))
st.info('AI detections and repair suggestions are preliminary; confirm with a qualified road engineer.')
mode = st.sidebar.radio('Analysis mode', ['Image analysis', 'Video analysis'])
key = 'image' if mode == 'Image analysis' else 'video'
if st.sidebar.button('Clear results and uploads'):
    st.session_state.pop(key+'_result', None)
    st.session_state[key+'_version'] = st.session_state.get(key+'_version', 0)+1
    st.rerun()
v = st.session_state.get(key+'_version',0)
conf = st.slider('Detection confidence', 0.10, 0.90, 0.15, 0.05, key=key+'_conf')

def save_upload(upload, root, index):
    folder = root / str(index)
    folder.mkdir(exist_ok=True)
    path = folder / Path(upload.name).name
    with path.open('wb') as f:
        f.write(upload.getbuffer())
    return str(path)

def run_job(uploads, fps=None):
    if not uploads:
        st.warning('Please upload a file first.')
        return
    if sum(u.size for u in uploads) > 200*1024*1024:
        st.error('Combined upload limit is 200 MB.')
        return
    bar = st.progress(0, text='Waiting for inference...')
    def progress(value, desc='Processing'):
        bar.progress(float(max(0,min(1,value))), text=desc)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [save_upload(u,root,i) for i,u in enumerate(uploads)]
            with inference_lock:
                if fps is None:
                    z = paths[0] if paths[0].lower().endswith('.zip') else None
                    result = process_images(True, None, [] if z else paths, z, conf, root, progress)
                else:
                    result = process_video(True, paths[0], conf, fps, root, progress)
            summary, media, report, repair, df, archive = result
            if fps is None:
                media = [(Path(path).read_bytes(), caption) for path,caption in media]
            else:
                media = Path(media).read_bytes()
            st.session_state[key+'_result'] = (summary,media,report,repair,df,Path(archive).read_bytes())
        bar.empty()
    except Exception as e:
        bar.empty()
        st.error(f'Analysis failed: {e}')

if key == 'image':
    st.subheader('Image analysis')
    kind = st.radio('Upload type', ['Single image','Multiple images / folder','ZIP archive'], horizontal=True)
    types=['jpg','jpeg','png','bmp','webp','tif','tiff']
    if kind == 'ZIP archive':
        u=st.file_uploader('Upload ZIP',type=['zip'],key=f'zip{v}'); uploads=[u] if u else []
    elif kind == 'Single image':
        u=st.file_uploader('Upload image',type=types,key=f'single{v}'); uploads=[u] if u else []
    else:
        folder=st.checkbox('Select an entire folder')
        uploads=st.file_uploader('Upload images',type=types,accept_multiple_files='directory' if folder else True,key=f'multi{v}{folder}')
    if st.button('Start image damage analysis',type='primary'):
        run_job(uploads)
else:
    st.subheader('Drone video analysis')
    st.caption('Maximum duration: 120 seconds. MP4 recommended. Output has no audio.')
    u=st.file_uploader('Upload video',type=['mp4','mov','avi','mkv','webm'],key=f'video{v}')
    fps=st.radio('Processing FPS',[5,10,15,30],horizontal=True)
    st.caption('5 FPS is recommended on free CPU hosting; higher FPS is slower.')
    if st.button('Start video damage detection',type='primary'):
        run_job([u] if u else [],fps)

if key+'_result' in st.session_state:
    summary,media,report,repair,df,archive=st.session_state[key+'_result']
    st.markdown(summary)
    if key=='image':
        for i in range(0,len(media),3):
            for col,(data,caption) in zip(st.columns(3),media[i:i+3]):
                col.image(data,caption=caption,use_container_width=True)
    else:
        st.video(media,format='video/mp4')
    with st.expander('Damage detection report',expanded=True):
        st.text(report)
    with st.expander('Repair recommendations',expanded=True):
        st.text(repair)
    st.dataframe(df,use_container_width=True)
    st.download_button('Download CSV',df.to_csv(index=False).encode(),file_name='road_damage_report.csv',mime='text/csv')
    st.download_button('Download complete results ZIP',archive,file_name='road_damage_results.zip',mime='application/zip')
