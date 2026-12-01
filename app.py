import base64
import io

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from model import MOTIFS, ROOT, SCENARIOS, load_model, predict, transform_image

st.set_page_config(page_title='Ruang Motif · Klasifikasi batik', layout='wide')
st.markdown("""<style>
.block-container{max-width:1120px;padding-top:2.8rem;padding-bottom:3rem}
.mast{border-bottom:2px solid #313b32;display:flex;justify-content:space-between;gap:1em;padding-bottom:.65rem;font:600 .72rem/1.5 system-ui;letter-spacing:.11em;color:#455247}
.head{display:flex;align-items:center;justify-content:space-between;gap:18px;margin:1.1rem 0}
.head h1,.prediction{font-family:Georgia,serif;font-weight:400;letter-spacing:-.055em}
.head h1{font-size:clamp(2.8rem,7vw,5rem);line-height:1;margin:0;padding:0;color:#242c25}
.head p{margin:.65rem 0;color:#4c544b;font-size:1rem}
.swatch{width:28%;height:94px;display:flex;overflow:hidden;border-radius:2px}
.swatch img{width:33.34%;height:100%;object-fit:cover}
.prediction{font-size:2.6rem;line-height:1.15;margin:0 0 .6rem;color:#374b3d}
.score{display:grid;grid-template-columns:6.2rem 1fr 3.4rem;align-items:center;gap:.5rem;margin:.65rem 0;font: .90rem system-ui}
.track{background:#e6e2d9;height:5px}.track i{display:block;background:#a86644;height:100%}
.score b{text-align:right;font-variant-numeric:tabular-nums}
@media(max-width:620px){.swatch{width:22%;height:64px}.swatch img{width:100%}.swatch img+img{display:none}.mast{font-size:.61rem}.block-container{padding-top:2rem}}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def checkpoint(scenario):
    torch.set_num_threads(2)
    return load_model(scenario)


@st.cache_data
def header_images():
    images = []
    for name in ['Kawung', 'Parang', 'Truntum']:
        with Image.open(ROOT / 'samples' / f'{name}.jpg') as im:
            thumbnail = ImageOps.fit(im.convert('RGB'), (130, 105))
            output = io.BytesIO()
            thumbnail.save(output, 'JPEG', quality=85)
        encoded = base64.b64encode(output.getvalue()).decode('ascii')
        images.append(f'<img alt="{name}" src="data:image/jpeg;base64,{encoded}">')
    return ''.join(images)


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


def studio():
    controls, images, results = st.columns([1, 1.35, 1.1], gap='large')
    with controls:
        st.subheader('Bahan uji')
        source = st.radio('Sumber gambar', ['Contoh dataset', 'Unggah foto'], horizontal=True)
        image = None
        if source == 'Contoh dataset':
            motif = st.selectbox('Motif contoh', MOTIFS)
            with Image.open(ROOT / 'samples' / f'{motif}.jpg') as sample:
                image = sample.convert('RGB')
        else:
            file = st.file_uploader('Foto batik', type=['jpg', 'jpeg', 'png', 'webp'],
                                    help='Maksimal 10 MB dan 12 megapiksel.')
            if file:
                try:
                    image = open_upload(file)
                except (ValueError, OSError, Image.DecompressionBombError, UnidentifiedImageError) as e:
                    st.error(str(e) if isinstance(e, ValueError) else 'Gambar tidak dapat dibuka. Pilih foto lain.')
        scenario = st.selectbox('Skenario pelatihan', list(SCENARIOS), index=3,
                                format_func=lambda s: f'{s} · {SCENARIOS[s]}')
        operation = st.radio('Perlakuan gambar', ['Asli', 'Kecerahan', 'Kontras'], horizontal=True)
        factor = 1.0 if operation == 'Asli' else st.select_slider(
            'Faktor pengali', options=[.90, .75, .60], value=.75,
            format_func=lambda v: number(v))
        if operation != 'Asli':
            st.caption('Faktor yang lebih kecil memberi penurunan lebih kuat.')
    if image is None:
        with images:
            st.info('Unggah foto untuk melihat gambar dan hasil klasifikasi.')
        return
    altered = transform_image(image, operation, factor)
    with images:
        st.subheader('Gambar yang diuji')
        st.image(preview(altered), caption='Asli' if operation == 'Asli' else f'{operation} × {number(factor)}',
                 width='stretch')
        if operation != 'Asli':
            with st.expander('Bandingkan dengan gambar asli'):
                st.image(preview(image), width='stretch')
        if source == 'Contoh dataset':
            st.caption(f'Label dataset · {motif}')
    with results:
        st.subheader('Prediksi motif')
        model = checkpoint(scenario)
        probs = predict(model, altered)
        idx = max(range(len(probs)), key=probs.__getitem__)
        st.markdown(f'<p class="prediction">{MOTIFS[idx]}</p>', unsafe_allow_html=True)
        for i in sorted(range(len(probs)), key=probs.__getitem__, reverse=True):
            value = probs[i] * 100
            st.markdown(f'<div class="score"><span>{MOTIFS[i]}</span><span class="track"><i style="width:{value:.4f}%"></i></span><b>{number(value)}%</b></div>', unsafe_allow_html=True)
        st.caption('Skor softmax untuk lima motif. Foto di luar lima kelas tetap mendapat salah satu label.')
        if operation != 'Asli':
            original = predict(model, image)
            original_idx = max(range(len(original)), key=original.__getitem__)
            st.write(f'Pada gambar asli, {scenario} memilih **{MOTIFS[original_idx]}** ({number(original[original_idx]*100)}%).')


def experiments():
    metrics = pd.read_csv(ROOT / 'data' / 'evaluasi.csv')
    st.subheader('Ketahanan pada 353 gambar uji')
    st.write('Empat checkpoint diuji pada gambar yang sama. Setiap baris tabel merangkum seluruh set uji untuk satu kondisi.')
    metric = st.radio('Metrik evaluasi', ['Macro-F1', 'Akurasi'], horizontal=True)
    field = {'Macro-F1': 'macro_f1', 'Akurasi': 'accuracy'}[metric]
    grid = metrics.pivot(index='condition', columns='scenario', values=field) * 100
    conditions = ['E0','B0.90','B0.75','B0.60','C0.90','C0.75','C0.60']
    grid = grid.loc[conditions, list(SCENARIOS)]
    grid.index = ['Asli', 'Redup × 0,90', 'Redup × 0,75', 'Redup × 0,60',
                  'Kontras × 0,90', 'Kontras × 0,75', 'Kontras × 0,60']
    grid.index.name = 'Kondisi uji'
    st.dataframe(grid.style.format('{:.2f}%').highlight_max(axis=1, props='font-weight:bold;color:#854224;background-color:#f0e3d7'), width='stretch')
    st.write('Pada kontras × 0,60, macro-F1 S1 turun **1,10 poin persentase** dari gambar asli. Pada S3, penurunannya **0,03 poin**. Perbandingan ini berasal dari satu seed dan satu pembagian data.')
    st.caption('S1 tanpa augmentasi · S2 kecerahan · S3 kontras · S4 gabungan. S4 menjadi pilihan awal demo berdasarkan macro-F1 validasi.')


st.markdown('<div class="mast"><span>INFORMATIKA · UNIVERSITAS MUHAMMADIYAH MALANG</span><span>PEMBELAJARAN MESIN</span></div>', unsafe_allow_html=True)
st.markdown('<div class="head"><div><h1>Ruang Motif</h1><p>Klasifikasi lima motif batik dengan MobileNetV3-Small.</p></div><div class="swatch">'+header_images()+'</div></div>', unsafe_allow_html=True)
view = st.radio('Halaman', ['Uji motif', 'Hasil eksperimen'], horizontal=True, label_visibility='collapsed')
st.divider()
if view == 'Uji motif':
    studio()
else:
    experiments()
st.divider()
st.caption('Tsabita Arni Safitri Azzila · Asa Saila Rahma  |  Citra contoh: M. T. D. Putra dan M. F. A. Zamzami, Mendeley Data V1, CC BY 4.0. DOI: 10.17632/5hp2dg7n3m.1.')
