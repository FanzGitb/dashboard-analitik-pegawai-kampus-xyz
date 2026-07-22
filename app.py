"""
Dashboard Analisis data Kampus XYZ
Oleh Kelompok 8:
- Muhammad Zulfan Fauzan
- Muhammad Nabil Irpi Syafei
- Rico Indra Kusuma

Framework yang digunakan:
- Streamlit
- Plotly
- Pandas
- Numpy

Dataset :
Data_Pegawai_Kampus_XYZ_Sheet1.csv

Cara Menjalankan :
streamlit run app.py
"""

python -m pip install plotly

# Import Libarary Yang Dibutuhkan
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from io import StringIO
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")


# Konfigurasi Dari Halaman
st.set_page_config(
    page_title="Dashboard Analisis Pegawai Kampus XYZ",
    layout="wide",
    initial_sidebar_state="expanded"
)


# CSS Untuk Tampilan Halaman
st.markdown("""
<style>
.main{
    background-color:#f8f9fa;
}

div[data-testid="metric-container"]{
    background:white;
    border-radius:12px;
    padding:15px;
    border:1px solid #DDDDDD;
    box-shadow:0px 2px 5px rgba(0,0,0,0.05);
}

h1{
    color:#1F4E79;
}

h2{
    color:#1F4E79;
}
h3{
    color:#1F4E79;
}

</style>
""",unsafe_allow_html=True)


# Header
st.title("Dashboard Analisis Data Pegawai Kampus XYZ")


# Fungsi Load Dataset
@st.cache_data
def load_dataset():
    df = pd.read_csv(
        "Data_Pegawai_Kampus_XYZ_Sheet1.csv"
    )

    return df


# Load Data
df = load_dataset()
# Menyimpan salinan data yang asli
df_raw = df.copy()

# -------------------
# Tahap Data Cleaning
# -------------------
st.sidebar.markdown("## ⚙ Data Cleaning")

# 1. Analisis Missing Value
missing_before = df.isnull().sum()

missing_percent = round(
    df.isnull().mean()*100,
    2
)

missing_table = pd.DataFrame({
    "Missing Value":
        missing_before,
    "Persentase (%)":
        missing_percent
})

# Imputasi Missing Value
categorical_columns = [
    "rumpun_ilmu",
    "pangkat",
    "jabatan_akademik",
    "sertifikasi"
]

for col in categorical_columns:
    if col in df.columns:
        df[col] = df[col].fillna(
            "Tidak Ada"
        )

if "tahun_sertifikasi" in df.columns:
    df["tahun_sertifikasi"] = (
        df["tahun_sertifikasi"]
        .fillna(0)
    )

if "tgl_jabatan_akademik" in df.columns:
    df["tgl_jabatan_akademik"] = (
        df["tgl_jabatan_akademik"]
        .fillna("Belum Ada")
    )

# 2. Analisis Data Duplikat
duplicate_before = df.duplicated().sum()
df = df.drop_duplicates()
duplicate_after = df.duplicated().sum()

# 3. Validasi Data Type
if "tgl_lahir" in df.columns:
    df["tgl_lahir"] = pd.to_datetime(
        df["tgl_lahir"],
        errors="coerce"
    )

if "tgl_jabatan_akademik" in df.columns:
    df["tgl_jabatan_akademik"] = pd.to_datetime(
        df["tgl_jabatan_akademik"],
        errors="coerce"
    )

if "tahun_sertifikasi" in df.columns:
    df["tahun_sertifikasi"] = (
        pd.to_numeric(
            df["tahun_sertifikasi"],
            errors="coerce"
        )
        .fillna(0)
        .astype(int)
    )

# 4. Konsistensi Data

text_columns = [
    "stat_aktif",
    "stat_pegawai",
    "ikatan_kerja",
    "rumpun_ilmu",
    "pendidikan",
    "pangkat",
    "jabatan_akademik",
    "sertifikasi",
    "jenj_prodi",
    "prodi",
    "fakultas"
]

for col in text_columns:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.title()
        )

# Validasi Jenis Kelamin
if "jk" in df.columns:
    df = df[
        df["jk"].isin(
            ["L","P"]
        )
    ]

# Feature Engineering
today = pd.Timestamp.today()
if "tgl_lahir" in df.columns:
    df["usia"] = (
        (
            today -
            df["tgl_lahir"]
        ).dt.days
        /365.25
    ).astype(int)

if "tgl_jabatan_akademik" in df.columns:
    df["tahun_jabatan"] = (
        df["tgl_jabatan_akademik"]
        .dt.year
    )

if "sertifikasi" in df.columns:
    df["bersertifikasi"] = np.where(
        df["sertifikasi"]
        ==
        "Tidak Ada",
        "Tidak",
        "Ya"
    )

if "stat_aktif" in df.columns:
    df["status_aktif"] = np.where(
        df["stat_aktif"]
        ==
        "Aktif",
        1,
        0
    )

# Deteksi Outlier (IQR)
Q1 = df["usia"].quantile(0.25)
Q3 = df["usia"].quantile(0.75)
IQR = Q3 - Q1
LOWER = Q1 - 1.5*IQR
UPPER = Q3 + 1.5*IQR

df["Outlier"] = np.where(
    (df["usia"]<LOWER)
    |
    (df["usia"]>UPPER),
    "Ya",
    "Tidak"
)

# Sidebar
st.sidebar.success("Data telah dibersihkan")
st.sidebar.write(
    "Jumlah Data :",len(df)
)

st.sidebar.write(
    "Jumlah Kolom :",len(df.columns)
)

st.sidebar.write(
    "Duplicate :",duplicate_before
)

st.sidebar.write(
    "Missing Value :",
    int(missing_before.sum())
)

st.sidebar.markdown("---")


# Sidebar Filter
st.sidebar.header("📌 Filter Dashboard")

# ====================
# Fakultas
# ====================
fakultas_list = sorted(df["fakultas"].dropna().unique())

selected_fakultas = st.sidebar.multiselect(
    "Fakultas",
    options=fakultas_list,
    default=fakultas_list
)

# ====================
# Program Studi
# ====================
prodi_list = sorted(df["prodi"].dropna().unique())

selected_prodi = st.sidebar.multiselect(
    "Program Studi",
    options=prodi_list,
    default=prodi_list
)

# ====================
# Pendidikan
# ====================
pendidikan_list = sorted(df["pendidikan"].dropna().unique())

selected_pendidikan = st.sidebar.multiselect(
    "Pendidikan",
    options=pendidikan_list,
    default=pendidikan_list
)

# ====================
# Status Pegawai
# ====================
statuspegawai_list = sorted(
    df["stat_pegawai"].dropna().unique()
)

selected_statuspegawai = st.sidebar.multiselect(
    "Status Pegawai",
    options=statuspegawai_list,
    default=statuspegawai_list
)

# ====================
# Status Aktif
# ====================
statusaktif_list = sorted(
    df["stat_aktif"].dropna().unique()
)

selected_statusaktif = st.sidebar.multiselect(
    "Status Aktif",
    options=statusaktif_list,
    default=statusaktif_list
)

# ====================
# Sertifikasi
# ====================
sertifikasi_list = sorted(
    df["bersertifikasi"].dropna().unique()
)

selected_sertifikasi = st.sidebar.multiselect(
    "Sertifikasi",
    options=sertifikasi_list,
    default=sertifikasi_list
)

# ====================
# Rentang Usia
# ====================
min_usia = int(df["usia"].min())
max_usia = int(df["usia"].max())

selected_usia = st.sidebar.slider(
    "Rentang Usia",
    min_value=min_usia,
    max_value=max_usia,
    value=(min_usia,max_usia)
)

# ====================
# Hilangkan Outlier
# ====================
hapus_outlier = st.sidebar.checkbox(
    "Hilangkan Outlier",
    value=False
)

# ====================
# Tombol Reset
# ====================
if st.sidebar.button("🔄 Reset Filter"):
    st.cache_data.clear()
    st.rerun()

# -------------------
# Filter Data
# -------------------
df_dashboard = df.copy()

df_dashboard = df_dashboard[
    df_dashboard["fakultas"]
    .isin(selected_fakultas)
]

df_dashboard = df_dashboard[
    df_dashboard["prodi"]
    .isin(selected_prodi)
]

df_dashboard = df_dashboard[
    df_dashboard["pendidikan"]
    .isin(selected_pendidikan)
]

df_dashboard = df_dashboard[
    df_dashboard["stat_pegawai"]
    .isin(selected_statuspegawai)
]

df_dashboard = df_dashboard[
    df_dashboard["stat_aktif"]
    .isin(selected_statusaktif)
]

df_dashboard = df_dashboard[
    df_dashboard["bersertifikasi"]
    .isin(selected_sertifikasi)
]

df_dashboard = df_dashboard[
    (
        df_dashboard["usia"]
        >=
        selected_usia[0]
    )
    &
    (
        df_dashboard["usia"]
        <=
        selected_usia[1]
    )
]


# -------------------
# Menghapus Outlier
# -------------------
if hapus_outlier:
    df_dashboard = df_dashboard[
        df_dashboard["Outlier"]=="Tidak"
    ]


# -------------------
# Ringkasan Eksekutif
# -------------------
st.header("Ringkasan Eksekutif")
total_pegawai = len(df_dashboard)

pegawai_aktif = (
    df_dashboard["status_aktif"]
    .sum()
)

pegawai_nonaktif = (
    total_pegawai
    -
    pegawai_aktif
)

pegawai_sertifikasi = (
    df_dashboard["bersertifikasi"]
    =="Ya"
).sum()

rata_usia = round(
    df_dashboard["usia"].mean(),
    1
)

jumlah_fakultas = (
    df_dashboard["fakultas"]
    .nunique()
)

jumlah_prodi = (
    df_dashboard["prodi"]
    .nunique()
)

# -------------------
# KPI Cards
# -------------------
kpi1,kpi2,kpi3,kpi4,kpi5,kpi6 = st.columns(6)

kpi1.metric(
    "💼 Total Pegawai",
    total_pegawai
)

kpi2.metric(
    "✅ Pegawai Aktif",
    pegawai_aktif
)

kpi3.metric(
    "🎓 Bersertifikasi",
    pegawai_sertifikasi
)

kpi4.metric(
    "📅 Rata-rata Usia",
    f"{rata_usia} Tahun"
)

kpi5.metric(
    "🏢 Fakultas",
    jumlah_fakultas
)

kpi6.metric(
    "📚 Program Studi",
    jumlah_prodi
)


# -------------------
# Insights Otomatis
# -------------------
st.subheader("Ringkasan Insight")

if len(df_dashboard)>0:
    fakultas_terbesar = (
        df_dashboard["fakultas"]
        .value_counts()
        .idxmax()
    )

    jumlah_fakultas_terbesar = (
        df_dashboard["fakultas"]
        .value_counts()
        .max()
    )

    pendidikan_terbesar = (
        df_dashboard["pendidikan"]
        .value_counts()
        .idxmax()
    )

    persentase_aktif = round(
        (
            pegawai_aktif
            /
            total_pegawai
        )
        *100,
        2
    )

    if len(
        df_dashboard[
            df_dashboard["tahun_sertifikasi"]>0
        ]
    )>0:
        tahun_sertifikasi = (
            df_dashboard[
                df_dashboard["tahun_sertifikasi"]>0
            ]
            ["tahun_sertifikasi"]
            .mode()[0]
        )
    else:
        tahun_sertifikasi="-"
    insight = f"""
• Fakultas dengan jumlah pegawai terbanyak adalah **{fakultas_terbesar}** sebanyak **{jumlah_fakultas_terbesar} pegawai**

• Pendidikan yang paling dominan adalah **{pendidikan_terbesar}**

• Persentase pegawai aktif mencapai **{persentase_aktif}%**

• Tahun sertifikasi yang paling sering muncul adalah **{tahun_sertifikasi}**

• Rata-rata usia pegawai adalah **{rata_usia} tahun**
"""
    st.info(insight)
else:
    st.warning(
        "Tidak ada data sesuai filter."
    )

st.markdown("---")


# -------------------
# Tab Dasboard
# -------------------
tab1,tab2,tab3,tab4,tab5,tab6,tab7 = st.tabs([
    "📊 Comparison",
    "📈 Time Series",
    "📉 Distribution",
    "🔍 Relationship",
    "🌳 Drill Down",
    "🌍 Geospasial",
    "📄 Dataset"
])

# -------------------
# Tab 1: Comparison Visualization
# -------------------
with tab1:
    st.subheader("📊 Comparison Visualization")
    col1, col2 = st.columns(2)

    # Bar Chart Fakultas
    with col1:
        fakultas_chart = (
            df_dashboard["fakultas"]
            .value_counts()
            .reset_index()
        )

        fakultas_chart.columns = [
            "Fakultas",
            "Jumlah Pegawai"
        ]

        fig = px.bar(
            fakultas_chart,
            x="Jumlah Pegawai",
            y="Fakultas",
            orientation="h",
            color="Jumlah Pegawai",
            text="Jumlah Pegawai",
            title="Jumlah Pegawai Berdasarkan Fakultas"
        )

        fig.update_layout(
            yaxis_title="",
            xaxis_title="Jumlah Pegawai"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Pendidikan
    with col2:
        pendidikan_chart = (
            df_dashboard["pendidikan"]
            .value_counts()
            .reset_index()
        )

        pendidikan_chart.columns=[
            "Pendidikan",
            "Jumlah Pegawai"
        ]

        fig = px.bar(
            pendidikan_chart,
            x="Pendidikan",
            y="Jumlah Pegawai",
            color="Jumlah Pegawai",
            text="Jumlah Pegawai",
            title="Pegawai Berdasarkan Pendidikan"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )
    st.markdown("---")

    col3,col4 = st.columns(2)

    # ------------------------------------------------------
    with col3:
        status_chart=(
            df_dashboard["stat_pegawai"]
            .value_counts()
            .reset_index()
        )

        status_chart.columns=[
            "Status",
            "Jumlah"
        ]

        fig=px.pie(
            status_chart,
            names="Status",
            values="Jumlah",
            hole=0.45,
            title="Status Pegawai"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ------------------------------------------------------
    with col4:
        aktif_chart=(
            df_dashboard["stat_aktif"]
            .value_counts()
            .reset_index()
        )

        aktif_chart.columns=[
            "Status",
            "Jumlah"
        ]

        fig=px.pie(
            aktif_chart,
            names="Status",
            values="Jumlah",
            hole=0.45,
            title="Status Aktif"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# -------------------
# Tab 2: Time Series
# -------------------
with tab2:
    st.subheader("📈 Time Series Visualization")
    sertifikasi = (
        df_dashboard[
            df_dashboard["tahun_sertifikasi"]>0
        ]

        .groupby(
            "tahun_sertifikasi"
        )
        .size()
        .reset_index(name="Jumlah")
    )

    if len(sertifikasi)>0:
        fig = px.line(
            sertifikasi,
            x="tahun_sertifikasi",
            y="Jumlah",
            markers=True,
            title="Trend Sertifikasi Pegawai"
        )

        fig.update_traces(
            line_width=4
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig = px.area(
            sertifikasi,
            x="tahun_sertifikasi",
            y="Jumlah",
            title="Area Chart Sertifikasi"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # --------------------------------------------

    if "tahun_jabatan" in df_dashboard.columns:
        trend_jabatan=(
            df_dashboard
            .dropna(
                subset=["tahun_jabatan"]
            )
            .groupby(
                "tahun_jabatan"
            )
            .size()
            .reset_index(name="Jumlah")
        )

        if len(trend_jabatan)>0:
            fig=px.line(
                trend_jabatan,
                x="tahun_jabatan",
                y="Jumlah",
                markers=True,
                title="Trend Jabatan Akademik"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

# -------------------
# Tab 3: Distribution
# -------------------
with tab3:
    st.subheader("📉 Distribution Visualization")
    col1,col2=st.columns(2)
    with col1:
        fig=px.histogram(
            df_dashboard,
            x="usia",
            nbins=15,
            marginal="rug",
            title="Distribusi Usia Pegawai"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:
        fig=px.box(
            df_dashboard,
            y="usia",
            points="outliers",
            title="Boxplot Usia Pegawai"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )
    st.markdown("---")
    col3,col4=st.columns(2)

    with col3:
        if len(
            df_dashboard[
                df_dashboard["tahun_sertifikasi"]>0
            ]
        )>0:
            fig=px.histogram(
                df_dashboard[
                    df_dashboard["tahun_sertifikasi"]>0
                ],

                x="tahun_sertifikasi",
                nbins=10,
                title="Distribusi Tahun Sertifikasi"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col4:
        if len(
            df_dashboard[
                df_dashboard["tahun_sertifikasi"]>0
            ]
        )>0:
            fig=px.box(
                df_dashboard[
                    df_dashboard["tahun_sertifikasi"]>0
                ],

                y="tahun_sertifikasi",
                title="Boxplot Tahun Sertifikasi"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

# -------------------
# Tab 4: Rlationship
# -------------------
with tab4:
    st.subheader("🔍 Relationship Visualization")
    relationship_df=(
        df_dashboard[
            df_dashboard["tahun_sertifikasi"]>0
        ]
    )
    if len(relationship_df)>0:
        fig=px.scatter(
            relationship_df,
            x="usia",
            y="tahun_sertifikasi",
            color="pendidikan",
            size_max=12,
            hover_data=[
                "fakultas",
                "prodi",
                "jabatan_akademik"
            ],

            title="Hubungan Usia dan Tahun Sertifikasi"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )
    st.markdown("---")

    usia_jabatan=(
        df_dashboard
        .groupby(
            "jabatan_akademik"
        )["usia"]
        .mean()
        .reset_index()
    )

    fig=px.bar(
        usia_jabatan,
        x="jabatan_akademik",
        y="usia",
        color="usia",
        text_auto=".1f",
        title="Rata-rata Usia Berdasarkan Jabatan Akademik"
    )

    fig.update_layout(
        xaxis_title="",
        yaxis_title="Rata-rata Usia"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )
    
# -------------------
# Tab 5: Drill Down
# -------------------
with tab5:
    st.subheader("🌳 Drill Down Visualization")
    st.write(
        """
Visualisasi ini memperlihatkan hubungan hierarki:

Fakultas -> Program Studi -> Jabatan Akademik
"""
    )

    drill = df_dashboard.copy()

    drill["jabatan_akademik"] = (
        drill["jabatan_akademik"]
        .fillna("Tidak Ada")
    )

    fig = px.sunburst(
        drill,
        path=[
            "fakultas",
            "prodi",
            "jabatan_akademik"
        ],

        title="Sunburst Fakultas -> Prodi -> Jabatan"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )
    st.markdown("---")

    fig = px.treemap(
        drill,
        path=[
            "fakultas",
            "prodi",
            "jabatan_akademik"
        ],
        
        title="Treemap Fakultas -> Prodi -> Jabatan"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# -------------------
# Tab 6: Geospasial
# -------------------
with tab6:
    st.subheader("🌍 Informasi Geospasial")
    st.write(
        """
Dataset tidak memiliki atribut spasial seperti Latitude, Longitude, Kota, Provinsi, Alamat sehingga visualisasi geospasial tidak dapat dibuat.
"""
    )

# -------------------
# Tab 7: Dataset
# -------------------
with tab7:
    st.subheader("📄 Dataset")
    st.write(
        f"Jumlah Record : **{len(df_dashboard)}**"
    )

    st.write(
        f"Jumlah Kolom : **{len(df_dashboard.columns)}**"
    )

    st.dataframe(
        df_dashboard,
        use_container_width=True,
        height=500
    )
    st.markdown("---")

    st.subheader("Statistik Dataset")

    st.dataframe(
        df_dashboard.describe(
            include="all"
        )
    )


# -------------------
# Download Dataset
# -------------------
st.markdown("---")
csv = df_dashboard.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="⬇ Download Dataset Hasil Cleaning",
    data=csv,
    file_name="pegawai_clean.csv",
    mime="text/csv"
)

# -------------------
# Informasi Data Cleaning
# -------------------
st.markdown("---")
with st.expander("🧹 Hasil Data Cleaning"):
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("Missing Value")
        st.dataframe(
            missing_table
        )

    with col2:
        cleaning_summary = pd.DataFrame({
            "Tahapan":[
                "Duplicate Sebelum",
                "Duplicate Sesudah",
                "Total Missing",
                "Jumlah Record",
                "Jumlah Kolom"
            ],

            "Nilai":[
                duplicate_before,
                duplicate_after,
                int(missing_before.sum()),
                len(df_dashboard),
                len(df_dashboard.columns)
            ]
        })

        st.dataframe(
            cleaning_summary
        )
    st.markdown("---")

    st.write("Outlier Usia")

    st.dataframe(
        df_dashboard["Outlier"]
        .value_counts()
        .rename_axis("Kategori")
        .reset_index(name="Jumlah")
    )

# -------------------
# DATA STORYTELLING
# -------------------

st.markdown("---")
st.header("📖 Data Storytelling")

if len(df_dashboard) > 0:

    # -----------------------------
    # Perhitungan Insight
    # -----------------------------

    fakultas_top = df_dashboard["fakultas"].value_counts().idxmax()
    fakultas_top_total = df_dashboard["fakultas"].value_counts().max()

    pendidikan_top = df_dashboard["pendidikan"].value_counts().idxmax()
    pendidikan_top_total = df_dashboard["pendidikan"].value_counts().max()

    rata_usia = round(df_dashboard["usia"].mean(),1)

    aktif = (df_dashboard["stat_aktif"]=="Aktif").sum()
    persen_aktif = round((aktif/len(df_dashboard))*100,2)

    sertifikasi = (df_dashboard["bersertifikasi"]=="Ya").sum()
    persen_sertifikasi = round((sertifikasi/len(df_dashboard))*100,2)

    if len(df_dashboard[df_dashboard["tahun_sertifikasi"]>0])>0:
        tahun_populer = (
            df_dashboard[df_dashboard["tahun_sertifikasi"]>0]
            ["tahun_sertifikasi"]
            .mode()[0]
        )
    else:
        tahun_populer = "-"

    # -----------------------------
    # Insight 1
    # -----------------------------

    st.subheader("Insight 1")
    st.success(f"""
Fakultas dengan jumlah pegawai terbesar adalah **{fakultas_top}**
dengan total **{fakultas_top_total} pegawai**.
Hal ini menunjukkan bahwa fakultas tersebut memiliki kebutuhan
sumber daya manusia paling tinggi dibandingkan fakultas lainnya,
baik untuk kegiatan akademik maupun administrasi.
""")

    # -----------------------------
    # Insight 2
    # -----------------------------

    st.subheader("Insight 2")
    st.success(f"""
Jenjang pendidikan yang paling dominan adalah
**{pendidikan_top}** sebanyak
**{pendidikan_top_total} pegawai**.
Komposisi pendidikan ini menunjukkan profil kompetensi pegawai
yang dimiliki institusi serta dapat menjadi dasar dalam
perencanaan pengembangan SDM.
""")

    # -----------------------------
    # Insight 3
    # -----------------------------

    st.subheader("Insight 3")
    st.success(f"""
Rata-rata usia pegawai berada pada kisaran
**{rata_usia} tahun**.
Distribusi usia ini memberikan gambaran mengenai
komposisi pegawai senior dan pegawai yang masih produktif,
sehingga dapat digunakan sebagai dasar dalam
perencanaan regenerasi pegawai beberapa tahun mendatang.
""")

    # -----------------------------
    # Insight 4
    # -----------------------------

    st.subheader("Insight 4")
    st.success(f"""
Sebanyak **{persen_aktif}%**
pegawai berstatus aktif.
Persentase ini menunjukkan bahwa sebagian besar pegawai
masih berkontribusi terhadap operasional institusi.
Apabila ditemukan persentase pegawai nonaktif yang cukup besar,
hal tersebut dapat menjadi perhatian dalam evaluasi pengelolaan SDM.
""")

    # -----------------------------
    # Insight 5
    # -----------------------------

    st.subheader("Insight 5")
    st.success(f"""
Sebanyak **{persen_sertifikasi}%**
pegawai telah memiliki sertifikasi profesional.
Tahun sertifikasi yang paling banyak muncul adalah
**{tahun_populer}**.
Informasi ini menunjukkan periode peningkatan aktivitas
sertifikasi pegawai serta dapat digunakan sebagai dasar
untuk merencanakan program sertifikasi pada tahun berikutnya.
""")

# Rekomendasi
st.markdown("---")
st.header("Rekomendasi")
st.success("""

1. Fokus pengembangan SDM pada fakultas dengan jumlah pegawai terbesar.

2. Tingkatkan program sertifikasi bagi pegawai yang belum tersertifikasi.

3. Persiapkan regenerasi pegawai berdasarkan distribusi usia.

4. Evaluasi pemerataan jabatan akademik antar program studi.

5. Dashboard ini dapat dijadikan dasar monitoring SDM secara berkala.

""")

# Footer
st.markdown("---")
st.markdown(
"""
<center>

Dashboard Data Pegawai Kampus XYZ

</center>
""",
unsafe_allow_html=True
)
