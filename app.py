import streamlit as st
import gspread
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from pythainlp.tokenize import word_tokenize
from pythainlp.corpus.common import thai_stopwords
from google.oauth2.service_account import Credentials
import json
import io

# ─── CONFIG ──────────────────────────────────────────────
SCOPES = [
    'https://spreadsheets.google.com/feeds',
    'https://www.googleapis.com/auth/drive'
]

CUSTOM_STOPWORDS = {
    'ครับ','ค่ะ','คะ','นะ','ๆ','และ','แต่','หรือ','ที่','ใน','ของ',
    'มาก','ได้','เป็น','มี','ให้','กับ','จะ','ไม่','ต้อง','ควร',
    'อยาก','อยู่','__check__',''
}

# ─── HELPERS ─────────────────────────────────────────────
def get_client():
    creds_dict = json.loads(st.secrets["GOOGLE_CREDENTIALS"])
    creds = Credentials.from_service_account_info(creds_dict, scopes=SCOPES)
    return gspread.authorize(creds)

@st.cache_data(ttl=60)
def load_feedbacks():
    client = get_client()
    sheet = client.open_by_key(st.secrets["SHEET_ID"]).worksheet('feedbacks')
    return pd.DataFrame(sheet.get_all_records())

@st.cache_data(ttl=60)
def load_employees():
    client = get_client()
    sheet = client.open_by_key(st.secrets["SHEET_ID"]).worksheet('employees')
    return pd.DataFrame(sheet.get_all_records())

def tokenize(text):
    if not text or str(text).strip() == '':
        return []
    stopwords = thai_stopwords() | CUSTOM_STOPWORDS
    tokens = word_tokenize(str(text), engine='newmm', keep_whitespace=False)
    return [t for t in tokens if t.strip() and t not in stopwords and len(t) > 1]

def word_freq(df, cols):
    freq = {}
    for col in cols:
        if col not in df.columns:
            continue
        for text in df[col].dropna():
            for word in tokenize(text):
                freq[word] = freq.get(word, 0) + 1
    return freq

def make_wordcloud(freq, colormap, title):
    if not freq:
        return None
    wc = WordCloud(
        width=800, height=380,
        background_color='white',
        colormap=colormap,
        max_words=60,
        collocations=False
    ).generate_from_frequencies(freq)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(title, fontsize=14, pad=10)
    return fig

# ─── APP ─────────────────────────────────────────────────
def main():
    st.set_page_config(page_title='360° Feedback Dashboard', page_icon='📊', layout='wide')
    st.title('📊 360° Feedback Dashboard')

    # Login
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.logged_in:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.subheader('🔐 Admin Login')
            pwd = st.text_input('รหัสผ่าน', type='password')
            if st.button('เข้าสู่ระบบ', use_container_width=True):
                if pwd == st.secrets.get("ADMIN_PASSWORD", "admin2024"):
                    st.session_state.logged_in = True
                    st.rerun()
                else:
                    st.error('รหัสผ่านไม่ถูกต้อง')
        return

    # Logout
    if st.sidebar.button('ออกจากระบบ'):
        st.session_state.logged_in = False
        st.rerun()

    if st.button('🔄 รีเฟรชข้อมูล'):
        st.cache_data.clear()
        st.rerun()

    # Load data
    try:
        df_fb  = load_feedbacks()
        df_emp = load_employees()
    except Exception as e:
        st.error(f'โหลดข้อมูลไม่ได้: {e}')
        return

    if df_fb.empty:
        st.info('ยังไม่มีข้อมูล Feedback')
        return

    # Select employee
    names = df_emp['nickname'].tolist() if not df_emp.empty else df_fb['nickname'].unique().tolist()
    selected = st.selectbox('👤 เลือกพนักงาน', ['ทุกคน'] + names)

    df = df_fb if selected == 'ทุกคน' else df_fb[df_fb['nickname'] == selected]

    # Metrics
    c1, c2, c3 = st.columns(3)
    c1.metric('Feedbacks ทั้งหมด', len(df))
    c2.metric('พนักงาน', df['nickname'].nunique() if selected == 'ทุกคน' else 1)
    c3.metric('เฉลี่ย/คน', round(len(df) / max(df['nickname'].nunique(), 1), 1))

    st.divider()

    # Word clouds
    s_cols = ['strength1', 'strength2', 'strength3']
    w_cols = ['weakness1', 'weakness2', 'weakness3']
    g_cols = ['suggestion1', 'suggestion2', 'suggestion3']

    tab1, tab2, tab3 = st.tabs(['💪 ข้อดี', '🔧 จุดพัฒนา', '💡 ข้อเสนอแนะ'])

    with tab1:
        freq = word_freq(df, s_cols)
        fig  = make_wordcloud(freq, 'YlGn', f'ข้อดีของ {selected}')
        if fig: st.pyplot(fig)
        if freq:
            top = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:10]
            st.write('**Top 10:**', ' · '.join(f'{w}({c})' for w, c in top))

    with tab2:
        freq = word_freq(df, w_cols)
        fig  = make_wordcloud(freq, 'OrRd', f'จุดพัฒนาของ {selected}')
        if fig: st.pyplot(fig)
        if freq:
            top = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:10]
            st.write('**Top 10:**', ' · '.join(f'{w}({c})' for w, c in top))

    with tab3:
        freq = word_freq(df, g_cols)
        fig  = make_wordcloud(freq, 'PuBu', f'ข้อเสนอแนะสำหรับ {selected}')
        if fig: st.pyplot(fig)
        if freq:
            top = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:10]
            st.write('**Top 10:**', ' · '.join(f'{w}({c})' for w, c in top))

    # Raw data
    with st.expander('📋 ดูข้อมูลดิบ'):
        st.dataframe(df, use_container_width=True)
        buf = io.BytesIO()
        df.to_excel(buf, index=False)
        st.download_button('⬇️ Export Excel', buf.getvalue(),
                           f'feedback_{selected}.xlsx',
                           'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

if __name__ == '__main__':
    main()
