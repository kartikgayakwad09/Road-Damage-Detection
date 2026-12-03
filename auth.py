import time, secrets, smtplib, ssl, re, threading, hmac, hashlib
from email.message import EmailMessage
import streamlit as st

@st.cache_resource
def rate_state():
    return threading.Lock(), []

def smtp_config():
    try: return dict(st.secrets.get('smtp',{}))
    except FileNotFoundError: return {}

def send_code(email,cfg):
    email=email.strip().lower()
    if not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+',email) or len(email)>254: raise ValueError('Enter a valid email.')
    allowed=[s.strip().lower() for s in cfg.get('allowed_emails',[]) if s.strip()]
    if allowed and email not in allowed: raise ValueError('This email is not authorised.')
    lock, history=rate_state();now=time.time()
    with lock:
        history[:]=[(t,e) for t,e in history if now-t<3600]
        if any(e==email and now-t<60 for t,e in history) or sum(e==email for t,e in history)>=5 or len(history)>=30: raise ValueError('OTP rate limit reached. Try again later.')
        history.append((now,email))
    code=f'{secrets.randbelow(1000000):06d}';salt=secrets.token_bytes(32)
    msg=EmailMessage();msg['From']=cfg.get('sender',cfg['username']);msg['To']=email;msg['Subject']='Road inspection login code';msg.set_content(f'Your verification code is {code}. It expires in 5 minutes. Ignore if not requested.')
    context=ssl.create_default_context()
    if int(cfg.get('port',465))==465:
        with smtplib.SMTP_SSL(cfg['host'],465,context=context,timeout=15) as server:
            server.login(cfg['username'],cfg['password']);server.send_message(msg)
    else:
        with smtplib.SMTP(cfg['host'],int(cfg.get('port',587)),timeout=15) as server:
            server.starttls(context=context);server.login(cfg['username'],cfg['password']);server.send_message(msg)
    return {'email':email,'salt':salt,'digest':hmac.new(salt,code.encode(),hashlib.sha256).digest(),'expires':time.time()+300,'attempts':0}

def login(generate_captcha):
    if st.session_state.get('verified'): return
    cfg=smtp_config();st.subheader('Login / verification')
    if cfg:
        st.caption('Email OTP expires in five minutes. Maximum five verification attempts.')
        email=st.text_input('Email address')
        if st.button('Send OTP'):
            if time.time()-st.session_state.get('last_otp_send',0)<60: st.warning('Please wait 60 seconds between requests.')
            else:
                st.session_state.last_otp_send=time.time()
                try: st.session_state.otp=send_code(email,cfg);st.success('OTP sent. Check your inbox.')
                except ValueError as e: st.error(str(e))
                except Exception: st.error('Email could not be sent. Check SMTP credentials and provider access.')
        with st.form('otp_form',clear_on_submit=True):
            answer=st.text_input('Six-digit OTP',type='password');verify=st.form_submit_button('Verify OTP')
        if verify:
            c=st.session_state.get('otp')
            if not c or c['expires']<time.time() or c['attempts']>=5: st.error('Request a new OTP.')
            else:
                c['attempts']+=1
                if hmac.compare_digest(hmac.new(c['salt'],answer.strip().encode(),hashlib.sha256).digest(),c['digest']):
                    st.session_state.verified=True;st.session_state.user_email=c['email'];st.session_state.pop('otp',None);st.rerun()
                else: st.error('Incorrect code.')
    else:
        st.info('Demo access: email OTP is not configured. CAPTCHA is not identity authentication.')
        if 'challenge' not in st.session_state: st.session_state.captcha,st.session_state.challenge=generate_captcha()
        st.image(st.session_state.captcha)
        with st.form('captcha_form',clear_on_submit=True):
            answer=st.text_input('Enter five characters');verify=st.form_submit_button('Verify')
        if verify:
            c=st.session_state.challenge
            if time.time()<c['expires'] and secrets.compare_digest(answer.strip().upper().encode(),c['code'].encode()):
                st.session_state.verified=True;st.rerun()
            st.session_state.captcha,st.session_state.challenge=generate_captcha();st.session_state.captcha_error=True;st.rerun()
        if st.session_state.pop('captcha_error',False):st.error('Incorrect or expired CAPTCHA.')
        if st.button('Refresh CAPTCHA'):
            st.session_state.captcha,st.session_state.challenge=generate_captcha();st.rerun()
    st.stop()
