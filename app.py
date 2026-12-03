import streamlit as st
st.set_page_config(page_title='AI Road Damage Detection V2',page_icon='🚧',layout='wide')
import time, tempfile, threading, io, zipfile, math
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter
import pandas as pd
import cv2
from auth import login
from engine import generate_captcha, process_images, process_video, model, inference_lock, detect_frame, jpeg_bytes, get_repair_info, create_repair_report
from reporting import estimate_rows, calculate, word_report
from streamlit.components.v1 import declare_component

st.title('AI Road Damage Detection | V2.0')
st.caption('Drone images • mobile camera • GPS • repair planning • inspection reports')
login(generate_captcha)
if st.sidebar.button('Log out'):
    for k in list(st.session_state): del st.session_state[k]
    st.rerun()
st.sidebar.caption('Signed in: '+st.session_state.get('user_email','CAPTCHA demo'))
st.sidebar.caption('Model classes: '+', '.join(model.names.values()))
st.info('Preliminary AI inspection only. Confirm damage, dimensions, costs and repairs on site. Never inspect while driving or standing in moving traffic.')
mode=st.sidebar.radio('Analysis mode',['Image analysis','Video analysis','Live mobile camera'])
key={'Image analysis':'image','Video analysis':'video','Live mobile camera':'live'}[mode]
if st.sidebar.button('Clear this mode’s results and uploads'):
    st.session_state.pop(key+'_result',None);st.session_state.pop(key+'_buffer',None)
    st.session_state[key+'_version']=st.session_state.get(key+'_version',0)+1;st.rerun()
v=st.session_state.get(key+'_version',0)
conf=st.sidebar.slider('Detection confidence',.10,.90,.20,.05,key=key+'_conf')
imgsz=st.sidebar.select_slider('Inference resolution',options=[640,960,1280],value=640 if key=='live' else 960,key=key+'_size')
st.sidebar.caption('Higher resolution may help small defects but is slower. Lower confidence can increase false detections.')

# User-triggered inspection location. The location is frozen with the report.
get_gps=declare_component('inspection_gps',path=str(Path(__file__).parent/'gps_component'))
with st.expander('Inspection location (optional GPS)',expanded=True):
    st.caption('Allow location permission on your phone. For uploaded drone images/videos, enter the actual site coordinates instead of your current location.')
    loc_mode=st.radio('Location source',['Not provided','Phone GPS','Manual coordinates'],horizontal=True,key=key+'_locmode')
    location=None
    if loc_mode=='Phone GPS':
        result=get_gps(key=key+'_gps',default=None)
        if isinstance(result,dict):
            try:
                lat,lon=float(result['lat']),float(result['lon']);accuracy=float(result['accuracy'])
                if math.isfinite(lat) and math.isfinite(lon) and -90<=lat<=90 and -180<=lon<=180 and math.isfinite(accuracy) and accuracy>=0:
                    location={'lat':lat,'lon':lon,'accuracy':accuracy,'captured_at':str(result.get('captured_at','')),'source':'Phone/browser GPS'}
            except (TypeError,ValueError,KeyError): pass
    elif loc_mode=='Manual coordinates':
        a,b=st.columns(2);lat=a.text_input('Latitude',key=key+'_lat');lon=b.text_input('Longitude',key=key+'_lon')
        if lat or lon:
            try:
                lat,lon=float(lat),float(lon)
                if not (-90<=lat<=90 and -180<=lon<=180):raise ValueError()
                location={'lat':lat,'lon':lon,'source':'Manual entry','captured_at':datetime.now(timezone.utc).isoformat()}
            except ValueError:st.warning('Enter valid latitude and longitude.')
    if location:
        st.write(f"Location: {location['lat']:.6f}, {location['lon']:.6f}")
        if 'accuracy' in location:st.caption(f"Reported GPS accuracy: {location['accuracy']:.1f} metres")
        st.markdown(f"[Open inspection location in Google Maps](https://www.google.com/maps?q={location['lat']},{location['lon']})")


def save_upload(upload,root,index):
    folder=root/str(index);folder.mkdir(exist_ok=True);path=folder/Path(upload.name).name
    path.write_bytes(upload.getbuffer());return str(path)

def store_result(summary,media,report,repair,df,archive,evidence):
    st.session_state[key+'_result']={'summary':summary,'media':media,'report':report,'repair':repair,'df':df,'archive':archive,'evidence':evidence,'location':location.copy() if location else None,'captured_at':datetime.now(timezone.utc).isoformat(),'id':str(time.time_ns())}

def run_job(uploads,fps=None,tiled=False,tracker='botsort.yaml'):
    if not uploads:st.warning('Please upload a file first.');return
    if sum(u.size for u in uploads)>200*1024*1024:st.error('Combined upload limit: 200 MB.');return
    bar=st.progress(0,text='Waiting for inference…')
    def progress(value,desc='Processing'):bar.progress(float(max(0,min(1,value))),text=desc)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);paths=[save_upload(u,root,i) for i,u in enumerate(uploads)]
            with inference_lock:
                if fps is None:
                    z=paths[0] if paths[0].lower().endswith('.zip') else None
                    result=process_images(True,None,[] if z else paths,z,conf,root,progress,imgsz=imgsz,tiled=tiled)
                else:result=process_video(True,paths[0],conf,fps,root,progress,imgsz=imgsz,tracker=tracker)
            summary,media,report,repair,df,archive,evidence=result
            if fps is None:media=[(after,caption) for caption,before,after in evidence]
            else:media=Path(media).read_bytes()
            store_result(summary,media,report,repair,df,Path(archive).read_bytes(),evidence)
    except Exception as e:st.error(f'Analysis failed: {e}')
    finally:bar.empty()

if key=='image':
    st.subheader('Image analysis')
    kind=st.radio('Upload type',['Single image','Multiple images / folder','ZIP archive'],horizontal=True)
    types=['jpg','jpeg','png','bmp','webp','tif','tiff']
    if kind=='ZIP archive':
        u=st.file_uploader('Upload ZIP',type=['zip'],key=f'zip{v}');uploads=[u] if u else []
    elif kind=='Single image':
        u=st.file_uploader('Upload image',type=types,key=f'single{v}');uploads=[u] if u else []
    else:
        folder=st.checkbox('Select an entire folder');uploads=st.file_uploader('Upload images',type=types,accept_multiple_files='directory' if folder else True,key=f'multi{v}{folder}')
    tiled=st.checkbox('Small damage mode (SAHI overlapping tiles)',value=False)
    st.caption('Enable tiled inference for detailed images or tiny defects. It is considerably slower on CPU and cannot recover details absent in the image.')
    if st.button('Start image damage analysis',type='primary'):run_job(uploads,tiled=tiled)
elif key=='video':
    st.subheader('Drone / mobile video analysis');st.caption('Maximum 120 seconds. Output video has no audio.')
    u=st.file_uploader('Upload video',type=['mp4','mov','avi','mkv','webm'],key=f'video{v}')
    fps=st.radio('Processing FPS',[5,10,15,30],horizontal=True)
    tracker=st.selectbox('Tracking algorithm',['botsort.yaml','bytetrack.yaml'],format_func=lambda x:'BoT-SORT (camera motion compensation)' if x.startswith('bo') else 'ByteTrack')
    st.caption('5 FPS / 640 resolution is faster on free CPU hosting. Higher FPS and resolution may improve coverage but increase computation. Tracking IDs can change.')
    if st.button('Start video damage detection',type='primary'):run_job([u] if u else [],fps,tracker=tracker)
else:
    st.subheader('Live mobile back camera')
    st.caption('Open the HTTPS app on your phone. Allow camera permission. Back camera is requested; your browser may select a different camera. Pause live streaming before other heavy analysis.')
    from streamlit_webrtc import webrtc_streamer,WebRtcMode
    import av
    facing=st.radio('Camera',['Back camera','Front camera'],horizontal=True)
    if key+'_buffer' not in st.session_state:st.session_state[key+'_buffer']={'lock':threading.Lock(),'latest':None,'error':None,'active':True}
    buf=st.session_state[key+'_buffer']
    def callback(frame):
        raw=frame.to_ndarray(format='bgr24')
        if not inference_lock.acquire(blocking=False):return frame
        try:
            # Actual processed frame retained, rather than overlaying stale boxes.
            annotated,records=detect_frame(raw,conf,imgsz,False)
            with buf['lock']:
                buf['latest']=(jpeg_bytes(raw),jpeg_bytes(annotated),records,datetime.now(timezone.utc).isoformat());buf['error']=None
            return av.VideoFrame.from_ndarray(annotated,format='bgr24')
        except Exception as exc:
            with buf['lock']:buf['error']=str(exc)
            return frame
        finally:inference_lock.release()
    ice=[{'urls':['stun:stun.l.google.com:19302']}]
    try:
        turn=st.secrets.get('turn',{})
        if turn:ice.append({'urls':turn['urls'],'username':turn['username'],'credential':turn['credential']})
    except FileNotFoundError:pass
    ctx=webrtc_streamer(key=f'camera-{v}',mode=WebRtcMode.SENDRECV,rtc_configuration={'iceServers':ice},media_stream_constraints={'video':{'facingMode':{'ideal':'environment' if facing=='Back camera' else 'user'},'width':{'ideal':1280},'height':{'ideal':720},'frameRate':{'ideal':5,'max':10}},'audio':False},video_frame_callback=callback,async_processing=True)
    if st.button('Capture latest analyzed frame and generate inspection',type='primary'):
        with buf['lock']:latest=buf['latest'];err=buf['error']
        if err:st.warning('Camera inference error: '+err)
        if not latest:st.warning('No analyzed frame yet. Start camera and allow processing first.')
        else:
            before,after,records,ts=latest
            if not ctx.state.playing:st.warning('Using last analyzed frame; camera is stopped.')
            rows=[]
            for label,score in records:
                info=get_repair_info(label);rows.append({'Damage Type':label,'Confidence (%)':round(score*100,2),'Repair Method':info['method'],'Repair Material':info['material'],'Recommendation':info['solution']})
            df=pd.DataFrame(rows,columns=['Damage Type','Confidence (%)','Repair Method','Repair Material','Recommendation'])
            counts=Counter(label for label,score in records);repair=create_repair_report(counts)
            report=f'Live camera snapshot: {ts}\nDetections: {len(records)}\n'+'\n'.join(f'{label}: {score*100:.1f}%' for label,score in records)
            archive=io.BytesIO()
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
                z.writestr('original.jpg',before);z.writestr('detected.jpg',after);z.writestr('report.txt',report);z.writestr('repair.txt',repair);z.writestr('detections.csv',df.to_csv(index=False))
            store_result(f'### Live snapshot | {len(records)} detections',[(after,'AI detection')],report,repair,df,archive.getvalue(),[(f'Captured at {ts}',before,after)])
            st.session_state[key+'_result']['captured_at']=ts
    st.caption('If the live stream cannot connect, use the phone photo capture below. Some networks need TURN relay configuration.')
    snapshot=st.camera_input('Fallback: take a photo (browser camera selection)',key=f'fallback{v}')
    if snapshot and st.button('Analyze captured photo'):run_job([snapshot])

if key+'_result' in st.session_state:
    r=st.session_state[key+'_result'];df=r['df'];st.divider();st.markdown(r['summary'])
    if key=='video':st.video(r['media'],format='video/mp4')
    else:
        for i in range(0,len(r['media']),3):
            for col,(data,caption) in zip(st.columns(3),r['media'][i:i+3]):col.image(data,caption=caption,use_container_width=True)
    if r['evidence']:
        with st.expander('Before and after AI analysis'):
            for label,before,after in r['evidence']:
                st.caption(label);a,b=st.columns(2);a.image(before,caption='Original');b.image(after,caption='AI annotated')
    if r['location']:
        loc=r['location'];st.caption(f"Report location: {loc['lat']:.6f}, {loc['lon']:.6f} ({loc['source']})")
    else:st.caption('Report location not supplied.')
    with st.expander('Damage detection report',expanded=True):st.text(r['report'])
    with st.expander('Repair recommendations',expanded=True):st.text(r['repair'])
    st.dataframe(df,use_container_width=True)
    st.subheader('Estimated repair cost and duration')
    st.caption('Enter total measured quantities for each damage class. Default rates and crew productivity are illustrative only; replace with actual local rates. No physical size is inferred from bounding boxes.')
    rows=estimate_rows(df)
    if len(rows):
        rows=st.data_editor(rows,disabled=['Damage type','Detected count'],hide_index=True,key='estimate_'+r['id'],column_config={n:st.column_config.NumberColumn(n,min_value=0.0,format='%.2f') for n in ['Measured quantity','Rate (INR/unit)','Crew output (unit/hour)']})
    a,b=st.columns(2);overhead=a.number_input('Mobilisation / other cost (INR)',min_value=0.,value=0.,key='overhead_'+r['id']);setup=b.number_input('Setup / other time (hours)',min_value=0.,value=0.,key='setup_'+r['id'])
    estimates,total,hours,complete=calculate(rows,overhead,setup)
    if complete:
        a,b=st.columns(2);a.metric('Estimated repair cost',f'₹{total:,.2f}');b.metric('Estimated crew work time',f'{hours:.2f} h')
    else:st.warning('Estimate incomplete: enter measured quantities, rates and productivity. Totals are partial, not a zero-cost conclusion.')
    st.dataframe(estimates,use_container_width=True)
    st.caption('Time assumes one sequential crew; add curing, traffic control and weather delays where relevant.')
    a,b=st.columns(2);a.download_button('Download CSV',df.to_csv(index=False).encode(),'road_damage_report.csv','text/csv');b.download_button('Download results ZIP',r['archive'],'road_damage_results.zip','application/zip')
    if st.button('Generate Word report (.docx)',type='primary',key='word_'+r['id']):
        try:
            data=word_report(mode,r['report'],r['repair'],df,r['evidence'],r['location'],estimates,total,hours,complete,overhead,setup,r['captured_at']);st.session_state['doc_'+key]=(r['id'],data)
        except Exception as e:st.error(f'Report generation failed: {e}')
    doc=st.session_state.get('doc_'+key)
    if doc and doc[0]==r['id']:st.download_button('Download Word report',doc[1],'road_inspection_report.docx','application/vnd.openxmlformats-officedocument.wordprocessingml.document')
