import base64
import io

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from model import MOTIFS, ROOT, SCENARIOS, load_model, predict, transform_image

st.set_page_config(page_title='Ruang Motif · Klasifikasi batik', layout='wide')
@st.cache_resource
def checkpoint(scenario):
    torch.set_num_threads(2)
    return load_model(scenario)


def number(x):
    return f'{x:.2f}'.replace('.', ',')


def preview(image):
    # Bound only the preview size. The prediction uses the original input.
    return ImageOps.contain(image, (550, 310))


def open_upload(file):
    if file.size > 10 * 1024 * 1024:
        raise ValueError('Ukuran berkas melebihi 10 MB.')
    with Image.open(io.BytesIO(file.getvalue())) as im:
        if im.format not in {'JPEG', 'PNG', 'WEBP'}:
            raise ValueError('Gunakan gambar JPG, PNG, atau WebP.')
        if im.width * im.height > 12_000_000:
            raise ValueError('Gunakan gambar berukuran maksimal 12 megapiksel.')
        return ImageOps.exif_transpose(im).convert('RGB')


def html(markup):
    st.html(markup)


def jpeg(image):
    buf = io.BytesIO()
    image.save(buf, 'JPEG', quality=91)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


@st.cache_data
def swatch(name, size):
    with Image.open(ROOT / 'samples' / f'{name}.jpg') as photo:
        return jpeg(ImageOps.fit(photo.convert('RGB'), size))


@st.cache_data
def banner_image():
    with Image.open(ROOT / 'samples' / 'Megamendung.jpg') as image:
        tile = image.convert('RGB')
    fabric = Image.new('RGB', (tile.width * 3, tile.height))
    for index in range(3):
        fabric.paste(ImageOps.mirror(tile) if index == 1 else tile, (index * tile.width, 0))
    return jpeg(fabric)


def appearance():
    textures = ''.join(
        f'.st-key-sample_{name} button::before{{background-image:url({swatch(name, (160, 130))})}}'
        for name in MOTIFS
    )
    html("""<style>
    .stApp {background:#f6f5f0;color:#192e42}
    .block-container {max-width:1280px;padding:3.9rem 3.3rem 2rem}
    .brand {font: bold 28px Georgia,serif;letter-spacing:-1.3px;color:#162f48;
            display:flex;align-items:center;gap:12px;white-space:nowrap}
    .flower {display:grid;grid-template-columns:repeat(2,14px);gap:2px;transform:rotate(45deg);margin:0 5px}
    .flower i {background:#a45233;border-radius:90% 15%;height:14px}
    .flower i:nth-child(2),.flower i:nth-child(3){border-radius:15% 90%}
    .banner {position:relative;isolation:isolate;overflow:hidden;background:#142e48;
             color:#fffaf0;border-radius:18px;padding:32px 38px;margin:4px 0 8px}
    .banner img {position:absolute;inset:0 0 0 auto;width:62%;height:100%;object-fit:cover;z-index:-2}
    .banner:after {content:"";position:absolute;inset:0;z-index:-1;
       background:linear-gradient(94deg,#142e48 39%,rgba(20,46,72,.95) 44%,rgba(20,46,72,.05) 79%)}
    .banner h1 {font:400 clamp(39px,4.4vw,64px)/1.08 Georgia,serif!important;
        color:#fffaf0;letter-spacing:-.045em;padding:12px 0 10px;margin:0}
    .banner em {color:#f1c698}
    .banner p {color:#e0e7ed;font-size:15px;max-width:50%;margin:0;line-height:1.55}
    .kicker {font:600 11px/1.5 system-ui;letter-spacing:1.8px;color:#efc594;text-transform:uppercase}
    .section {font:600 19px/1.4 system-ui;letter-spacing:-.5px;color:#162f48;margin:0}
    .muted {font:400 13px/1.55 system-ui;color:#596775}
    .st-key-nav [role=radiogroup] {justify-content:flex-end;gap:6px}
    .st-key-nav [role=radiogroup] label {margin:0;padding:9px 16px;border-radius:30px;color:#52616c}
    .st-key-nav [role=radiogroup] label>div:first-child {display:none}
    .st-key-nav label:has(input:checked){background:#172f46;color:white}
    .st-key-nav label:has(input:checked) p {color:white!important}
    @media(min-width:761px){
      .st-key-nav [data-testid=stRadio] {display:flex;justify-content:flex-end}
      .st-key-nav [data-testid=stElementContainer] {margin-left:auto}
    }
    @media(min-width:1150px){.st-key-inputs,.st-key-photo,.st-key-outcome{min-height:482px}}
    .st-key-nav label:focus-within {outline:2px solid #c58554}
    .st-key-nav label p {font-size:14px!important;font-weight:600}
    .st-key-inputs,.st-key-photo,.st-key-outcome,.st-key-evaluation {
       background:#fff;border:1px solid #e2e2da;border-radius:17px;padding:21px;
       box-shadow:0 4px 12px #192e4205}
    .st-key-inputs,.st-key-photo {background:#e2ecf3;border-color:#c5d6e2}
    .st-key-inputs [data-testid="stFileUploaderDropzone"],
    .st-key-inputs [data-baseweb="select"]>div {background:#f2f7fa;border-color:#b5c9d8}
    .st-key-photo .photo {background:#c7dae8;color:#173652}
    .st-key-photo .tag {background:#c1d6e6;color:#183a53}
    .st-key-inputs .muted,.st-key-photo .muted {color:#41586b}
    .st-key-outcome {background:linear-gradient(145deg,#1c405f,#112b44);border-color:#193852}
    .st-key-outcome .section,.st-key-outcome .winner {color:#fff8ed}
    .st-key-outcome .muted,.st-key-outcome [data-testid="stCaptionContainer"] p {color:#c7d9e8}
    .st-key-outcome .tag {background:#355774;color:#f2f7fa}
    .st-key-outcome .row {color:#e0ebf5}
    .st-key-outcome .first {color:#ffd29e}
    .st-key-outcome .track {background:#395871}
    .st-key-outcome .track i {background:#9ec6e5}
    .st-key-outcome .first+.track i {background:#efb473}
    .st-key-gallery [data-testid="stHorizontalBlock"] {gap:7px;flex-wrap:nowrap!important}
    .st-key-gallery [data-testid="stColumn"] {min-width:0!important;flex:1 1 0!important}
    .st-key-gallery button {width:100%;border-radius:10px;padding:2px;min-height:0;
       border:2px solid transparent;background:transparent;transition:transform .18s ease}
    .st-key-gallery button:hover {transform:translateY(-3px);border-color:#caa98b}
    .st-key-gallery button[kind=primary]{border-color:#a45233}
    .st-key-gallery button::before {content:"";display:block;width:100%;height:48px;
       border-radius:6px;background-size:cover;background-position:center}
    .st-key-gallery button p {position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
    .st-key-gallery button>div{position:absolute}
    .st-key-inputs [data-testid=stWidgetLabel] p {font-weight:600;color:#34465a;font-size:14px}
    .st-key-inputs [role=radiogroup]{gap:9px}
    .st-key-inputs [role=radiogroup] label {margin:0}
    .st-key-inputs [role=radiogroup] p{font-size:14px}
    .photo {background:#f2f0e9;display:grid;place-items:center;overflow:hidden;
            height:300px;border-radius:11px}
    .photo img {height:100%;width:100%;object-fit:contain;max-height:300px}
    .meta,.row,.foot {display:flex;align-items:center;justify-content:space-between;gap:10px}
    .tag {color:#435d66;background:#edf2f2;padding:4px 10px;border-radius:15px;font-size:12px}
    .winner {font:400 clamp(31px,3vw,43px)/1.1 Georgia,serif;letter-spacing:-.05em;
             color:#193a54;margin:13px 0 4px}
    .row {font:500 14px/1.5 system-ui;color:#4b5b66;font-variant-numeric:tabular-nums}
    .first {color:#96462a;font-weight:700}
    .track {height:7px;border-radius:8px;overflow:hidden;background:#efeee9;margin:6px 0 14px}
    .track i {display:block;height:100%;background:#8199ac;border-radius:8px}
    .first+.track i {background:#af5937}
    .foot {border-top:1px solid #d9dcd9;padding-top:16px;margin-top:8px;flex-wrap:wrap}
    .foot a {color:#465f71}
    .scroll {overflow-x:auto}
    .scroll table {width:100%;border-collapse:collapse;white-space:nowrap}
    .scroll th,.scroll td {font-size:14px;text-align:right;padding:12px;border:0;border-bottom:1px solid #ecece7}
    .scroll th:first-child,.scroll td:first-child {text-align:left}
    .scroll th {background:#f3f4f4;color:#18354c}
    .scroll .best {background:#f8eee3;color:#8f4125;font-weight:bold}
    @media(max-width:1000px){
      .block-container{padding:3.8rem 1rem 2rem}
      .st-key-inputs,.st-key-photo,.st-key-outcome{padding:14px}
      .banner{padding:24px}
    }
    @media(max-width:760px){
      .st-key-nav [role=radiogroup]{justify-content:flex-start}
      .banner img{width:100%}
      .banner:after{background:linear-gradient(90deg,#10273ff5,#10273f97)}
      .banner p{max-width:100%;font-size:14px}
      .banner h1{font-size:37px!important}
      .kicker{font-size:10px;letter-spacing:1px}
      .st-key-gallery button::before{height:56px}
    }
    """ + textures + '</style>')


def choose_motif(name):
    st.session_state.motif = name


def select_image():
    source = st.radio('Sumber gambar', ['Contoh dataset', 'Unggah foto'], horizontal=True,
                      label_visibility='collapsed')
    if source == 'Contoh dataset':
        st.session_state.setdefault('motif', MOTIFS[0])
        motif = st.session_state.motif
        with st.container(key='gallery'):
            for col, name in zip(st.columns(5), MOTIFS):
                col.button(name, key=f'sample_{name}', help=name, width='stretch',
                           type='primary' if name == motif else 'secondary',
                           on_click=choose_motif, args=(name,))
        html(f'<div class="muted">Motif contoh · <b>{motif}</b></div>')
        with Image.open(ROOT / 'samples' / f'{motif}.jpg') as sample:
            return sample.convert('RGB'), motif
    file = st.file_uploader('Foto batik', type=['jpg', 'jpeg', 'png', 'webp'],
                            help='Maksimal 10 MB dan 12 megapiksel.')
    if file:
        try:
            return open_upload(file), None
        except (ValueError, OSError, Image.DecompressionBombError, UnidentifiedImageError) as error:
            st.error(str(error) if isinstance(error, ValueError) else 'Gambar gagal dibuka. Pilih foto lain.')
    return None, None


def show_result(model, altered, original, label, operation):
    scores = predict(model, altered)
    ranking = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    winner = MOTIFS[ranking[0]]
    if label:
        note = 'Sesuai dengan label contoh' if label == winner else f'Label contoh sebenarnya {label}'
    else:
        note = 'Prediksi untuk foto unggahan'
    rows = []
    for pos, idx in enumerate(ranking):
        value = scores[idx] * 100
        color = 'first' if pos == 0 else ''
        rows.append(f'<div class="row {color}"><span>{MOTIFS[idx]}</span><b>{number(value)}%</b></div>'
                    f'<div class="track"><i style="width:{value:.5f}%"></i></div>')
    html(f'<div class="winner">{winner}</div><div class="muted">{note}</div>')
    html('<div>' + ''.join(rows) + '</div>')
    if operation != 'Asli':
        base = predict(model, original)
        top = max(range(len(base)), key=base.__getitem__)
        st.caption(f'Gambar asli diprediksi sebagai {MOTIFS[top]} ({number(base[top]*100)}%).')
    html('<div class="muted">Skor softmax hanya mencakup lima motif. Foto lain juga akan mendapat salah satu label.</div>')


def studio():
    controls, photo, result = st.columns([1.06, 1.3, 1.1], gap='small')
    with controls, st.container(key='inputs'):
        html('<div class="section">Pilih gambar</div>')
        image, label = select_image()
        scenario = st.selectbox('Skenario pelatihan', list(SCENARIOS), index=3,
                                format_func=lambda s: f'{s} · {SCENARIOS[s]}')
        operation = st.radio('Kondisi gambar', ['Asli', 'Kecerahan', 'Kontras'], horizontal=True)
        factor = 1.0
        if operation != 'Asli':
            factor = st.select_slider('Faktor pengali', options=[.90, .75, .60], value=.75, format_func=number)
            st.caption('Semakin kecil faktor, semakin kuat penurunannya.')
        else:
            html('<div class="muted">Pilih kecerahan atau kontras untuk menguji perubahan pada foto.</div>')
    with photo, st.container(key='photo'):
        condition = 'Asli' if operation == 'Asli' else f'{operation} × {number(factor)}'
        html(f'<div class="meta"><span class="section">Pratinjau</span><span class="tag">{condition}</span></div>')
        if image is None:
            html('<div class="photo">Pilih foto untuk memulai</div>')
        else:
            altered = transform_image(image, operation, factor)
            url = jpeg(ImageOps.contain(altered, (960, 900)))
            html(f'<div class="photo"><img alt="Gambar uji batik" src="{url}"></div>')
            html(f'<div class="meta muted"><span>{label or "Foto unggahan"}</span>'
                 f'<span>{image.width} × {image.height} px</span></div>')
            with st.expander('Lihat gambar asli'):
                st.image(image, width='stretch')
    with result, st.container(key='outcome'):
        html(f'<div class="meta"><span class="section">Prediksi motif</span><span class="tag">{scenario}</span></div>')
        if image is None:
            html('<div class="muted">Hasil klasifikasi akan muncul setelah foto diunggah.</div>')
        else:
            show_result(checkpoint(scenario), altered, image, label, operation)


def experiments():
    metrics = pd.read_csv(ROOT / 'data' / 'evaluasi.csv')
    with st.container(key='evaluation'):
        html('<div class="section">Perbandingan empat skenario</div>')
        metric = st.radio('Metrik evaluasi', ['Macro-F1', 'Akurasi'], horizontal=True, label_visibility='collapsed')
        field = {'Macro-F1': 'macro_f1', 'Akurasi': 'accuracy'}[metric]
        grid = metrics.pivot(index='condition', columns='scenario', values=field) * 100
        conditions = ['E0','B0.90','B0.75','B0.60','C0.90','C0.75','C0.60']
        grid = grid.loc[conditions, list(SCENARIOS)]
        grid.index = ['Asli', 'Redup × 0,90', 'Redup × 0,75', 'Redup × 0,60',
                      'Kontras × 0,90', 'Kontras × 0,75', 'Kontras × 0,60']
        rows = []
        for condition, row in grid.iterrows():
            cells = ''.join(f'<td class="{"best" if v == row.max() else ""}">{number(v)}%</td>' for v in row)
            rows.append(f'<tr><td>{condition}</td>{cells}</tr>')
        heads = ''.join(f'<th>{s}</th>' for s in SCENARIOS)
        html(f'<div class="scroll"><table><thead><tr><th>Kondisi uji</th>{heads}</tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table></div>')
        st.caption(f'Nilai {metric} tertinggi di setiap baris ditandai warna terakota. Geser tabel ke samping bila perlu.')
        st.write('S1 tanpa augmentasi · S2 kecerahan · S3 kontras · S4 gabungan')
        st.download_button('Unduh hasil lengkap', (ROOT / 'data' / 'evaluasi.csv').read_bytes(),
                           'evaluasi.csv', 'text/csv', icon=':material/download:')
        st.caption('S4 dipilih untuk demo berdasarkan macro-F1 validasi. Hasil berasal dari satu seed dan satu pembagian data.')
        if metric == 'Macro-F1':
            st.write('Pada kontras × 0,60, macro-F1 S1 turun **1,10 poin persentase** dari gambar asli. Pada S3, penurunannya **0,03 poin**.')


appearance()
brand, nav = st.columns([1, 1.45], vertical_alignment='center')
with brand:
    html('<div class="brand"><span class="flower" aria-hidden="true"><i></i><i></i><i></i><i></i></span>Ruang Motif</div>')
with nav, st.container(key='nav'):
    view = st.radio('Halaman', ['Uji motif', 'Hasil eksperimen'], horizontal=True, label_visibility='collapsed')
testing = view == 'Uji motif'
heading = 'Kenali motif <em>batik</em>' if testing else 'Hasil <em>eksperimen</em>'
description = ('Pilih contoh atau unggah foto untuk mengenali satu dari lima motif batik Indonesia.'
               if testing else 'Empat model diuji pada 353 gambar yang sama dalam tujuh kondisi pencahayaan dan kontras.')
html(f'<div class="banner"><img src="{banner_image()}" alt="Batik Megamendung">'
     f'<div class="kicker">Klasifikasi citra · MobileNetV3-Small</div><h1>{heading}</h1><p>{description}</p></div>')
if testing:
    studio()
else:
    experiments()
html('<div class="foot muted"><div>Tsabita Arni Safitri Azzila &amp; Asa Saila Rahma<br>'
     'Informatika · Universitas Muhammadiyah Malang</div>'
     '<div>Foto oleh M. T. D. Putra dan M. F. A. Zamzami<br>'
     '<a href="https://doi.org/10.17632/5hp2dg7n3m.1" target="_blank">Mendeley Data V1</a> · CC BY 4.0</div></div>')
