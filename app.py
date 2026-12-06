"""
Dashboard Basis Donatur YMA
Sumber analisis: notebook "Testing Analisis Alanditra" (bagian 3, 5-10)
Jalankan: streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------------------------------
# Konfigurasi halaman
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Donatur YMA",
    page_icon="📊",
    layout="wide",
)

WARNA_STATUS = {"Aktif": "#2E9E6B", "Berisiko": "#E8A33D", "Churn": "#D6543F"}
URUTAN_STATUS = ["Aktif", "Berisiko", "Churn"]
WARNA_UTAMA = "#1F6F8B"
DATA_DEFAULT = Path(__file__).parent / "data_dashboard_donatur.csv"

# Tanggal Ramadan dari notebook (bagian 9.1). Perlu dicek ulang dengan kalender.
RAMADAN = {
    2020: ("2020-04-24", "2020-05-24"),
    2021: ("2021-04-13", "2021-05-13"),
    2022: ("2022-04-03", "2022-05-02"),
    2023: ("2023-03-23", "2023-04-22"),
    2024: ("2024-03-12", "2024-04-10"),
    2025: ("2025-03-01", "2025-03-31"),
    2026: ("2026-02-19", "2026-03-21"),
}


# --------------------------------------------------------------------------
# Helper format
# --------------------------------------------------------------------------
def rb(x) -> str:
    """1234567 -> '1.234.567'"""
    return f"{int(round(x)):,}".replace(",", ".")


def rupiah(x) -> str:
    return "Rp" + rb(x)


def rupiah_singkat(x) -> str:
    if x >= 1e9:
        return f"Rp{x / 1e9:,.2f} miliar".replace(",", "X").replace(".", ",").replace("X", ".")
    if x >= 1e6:
        return f"Rp{x / 1e6:,.1f} juta".replace(",", "X").replace(".", ",").replace("X", ".")
    return rupiah(x)


def persen(x, digit=1) -> str:
    return f"{x:.{digit}f}%".replace(".", ",")


# --------------------------------------------------------------------------
# Load data
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat data...")
def muat_data(sumber) -> pd.DataFrame:
    df = pd.read_csv(sumber)
    df["tgl_donasi"] = pd.to_datetime(df["tgl_donasi"])
    df["program"] = df["program"].astype(str).str.strip()
    df["akad"] = df["akad"].astype(str).str.strip().str.lower()
    return df


# --------------------------------------------------------------------------
# Sidebar: sumber data + asumsi (semua angka batas di satu tempat)
# --------------------------------------------------------------------------
st.sidebar.title("⚙️ Pengaturan")

file_unggah = st.sidebar.file_uploader("Ganti dataset (opsional, CSV)", type="csv")
if file_unggah is not None:
    df = muat_data(file_unggah)
elif DATA_DEFAULT.exists():
    df = muat_data(DATA_DEFAULT)
else:
    st.error(
        "File `data_dashboard_donatur.csv` tidak ditemukan di folder aplikasi. "
        "Letakkan file di folder yang sama dengan `app.py`, atau unggah lewat sidebar."
    )
    st.stop()

kolom_wajib = {"tgl_donasi", "id_transaksi", "id_donor", "program", "akad", "nominal"}
if not kolom_wajib.issubset(df.columns):
    st.error(f"Kolom wajib tidak lengkap. Dibutuhkan: {', '.join(sorted(kolom_wajib))}")
    st.stop()

CUTOFF_DATA = df["tgl_donasi"].max()

with st.sidebar.expander("Definisi status donatur", expanded=True):
    CUTOFF = pd.Timestamp(
        st.date_input("Tanggal acuan (cutoff)", CUTOFF_DATA.date(),
                      help="Semua hitungan 'berapa hari lalu' dihitung dari tanggal ini.")
    )
    AKTIF_HARI = st.number_input("Aktif: donasi terakhir ≤ ... hari", 30, 365, 180, 10)
    CHURN_HARI = st.number_input("Churn: donasi terakhir > ... hari", 181, 1095, 365, 30)

with st.sidebar.expander("Daftar prioritas follow-up", expanded=False):
    MIN_DONASI = st.number_input("Minimal jumlah donasi", 1, 20, 2)
    TOP_N = st.number_input("Ukuran daftar prioritas", 100, 5000, 1000, 100)
    CS_PER_HARI = st.number_input("Kapasitas CS per hari kerja", 10, 500, 50, 10)
    TELEPON_TOP = st.number_input("Prioritas 1-... lewat telepon", 0, 1000, 100, 10)
    TANGGAL_MULAI = pd.Timestamp(st.date_input("Tanggal mulai kontak", pd.Timestamp("2026-11-30")))
    LIBUR_TEXT = st.text_input("Hari libur (YYYY-MM-DD, pisahkan koma)", "2026-12-25")

with st.sidebar.expander("Analisis program", expanded=False):
    MIN_DONATUR_PROGRAM = st.number_input("Min. donatur pertama per program", 20, 1000, 100, 10)

LIBUR = [t.strip() for t in LIBUR_TEXT.split(",") if t.strip()]
st.sidebar.caption(
    "Mengubah angka di atas langsung menghitung ulang status donatur, "
    "daftar prioritas, dan jadwal."
)


# --------------------------------------------------------------------------
# Perhitungan (di-cache; otomatis dihitung ulang kalau asumsi berubah)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def hitung_donor(df, cutoff, aktif, churn):
    donor = df.groupby("id_donor").agg(
        donasi_pertama=("tgl_donasi", "min"),
        donasi_terakhir=("tgl_donasi", "max"),
        jumlah_donasi=("id_donor", "size"),
        total_nominal=("nominal", "sum"),
    )
    donor["hari_sejak_terakhir"] = (cutoff - donor["donasi_terakhir"]).dt.days
    donor["status"] = np.select(
        [donor["hari_sejak_terakhir"] <= aktif, donor["hari_sejak_terakhir"] <= churn],
        ["Aktif", "Berisiko"],
        default="Churn",
    )
    return donor


@st.cache_data(show_spinner=False)
def hitung_prioritas(df, donor, min_donasi, top_n, cs_per_hari, telepon_top, tgl_mulai, libur):
    pool = donor[(donor["status"] != "Aktif") & (donor["jumlah_donasi"] >= min_donasi)].copy()
    n_pool = len(pool)
    if n_pool == 0:
        return pd.DataFrame(), 0

    pool["skor_R"] = pool["hari_sejak_terakhir"].rank(pct=True, ascending=False) * 100
    pool["skor_F"] = pool["jumlah_donasi"].rank(pct=True) * 100
    pool["skor_M"] = pool["total_nominal"].rank(pct=True) * 100
    pool["skor"] = ((pool["skor_R"] + pool["skor_F"] + pool["skor_M"]) / 3).round(1)

    pool = (
        pool.reset_index()
        .sort_values(["skor", "total_nominal", "id_donor"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    pr = pool.head(top_n).copy()
    pr["prioritas"] = np.arange(1, len(pr) + 1)

    idx = df.groupby("id_donor")["tgl_donasi"].idxmax()
    pr["program_terakhir"] = pr["id_donor"].map(df.loc[idx].set_index("id_donor")["program"])

    pr["alasan"] = (
        "Terakhir donasi " + pr["hari_sejak_terakhir"].astype(str) + " hari lalu; "
        + pr["jumlah_donasi"].astype(str) + "x donasi; total "
        + pr["total_nominal"].map(lambda v: "Rp" + rb(v)) + "; status " + pr["status"]
    )

    hari_kerja = pd.bdate_range(tgl_mulai, periods=max(400, top_n // max(cs_per_hari, 1) + 30),
                                freq="C", holidays=list(libur))
    slot = ((pr["prioritas"] - 1) // cs_per_hari).to_numpy()
    pr["tanggal_kontak"] = hari_kerja[slot]
    pr["minggu_ke"] = ((pr["tanggal_kontak"] - hari_kerja[0]).dt.days // 7) + 1
    pr["channel"] = np.where(pr["prioritas"] <= telepon_top, "Telepon", "WA personal")
    return pr, n_pool


@st.cache_data(show_spinner=False)
def hitung_ramadan(df, donor, cutoff):
    d = df[["id_donor", "nominal", "tgl_donasi"]].copy()
    d["tahun_ramadan"] = np.nan
    for th, (a, b) in RAMADAN.items():
        d.loc[d["tgl_donasi"].between(pd.Timestamp(a), pd.Timestamp(b)), "tahun_ramadan"] = th
    d["di_ramadan"] = d["tahun_ramadan"].notna()

    per = d.groupby("id_donor").agg(
        n=("id_donor", "size"),
        n_ramadan=("di_ramadan", "sum"),
        ramadan_berbeda=("tahun_ramadan", "nunique"),
        pertama=("tgl_donasi", "min"),
        total=("nominal", "sum"),
    )
    hanya = per[per["n"] == per["n_ramadan"]]
    ada_2026 = set(d.loc[d["tahun_ramadan"] == 2026, "id_donor"])
    lewat_2026 = hanya[~hanya.index.isin(ada_2026) & (hanya["pertama"] < pd.Timestamp(RAMADAN[2026][0]))]
    return per, hanya, lewat_2026


@st.cache_data(show_spinner=False)
def hitung_pindah_akad(df, cutoff, aktif):
    h = (
        df.sort_values(["id_donor", "tgl_donasi", "nominal"])
        .drop_duplicates(["id_donor", "tgl_donasi"], keep="last")[["id_donor", "tgl_donasi", "akad"]]
        .reset_index(drop=True)
    )
    h["akad_sebelumnya"] = h.groupby("id_donor")["akad"].shift(1)
    h["donasi_berikutnya"] = h.groupby("id_donor")["tgl_donasi"].shift(-1)

    e = h[h["akad_sebelumnya"].notna() & (h["tgl_donasi"] <= cutoff - pd.Timedelta(days=aktif))].copy()
    e["pindah_akad"] = e["akad"] != e["akad_sebelumnya"]
    e["tidak_kembali"] = e["donasi_berikutnya"].isna() | (
        (e["donasi_berikutnya"] - e["tgl_donasi"]).dt.days > aktif
    )
    hasil = e.groupby("pindah_akad")["tidak_kembali"].agg(jumlah_kejadian="size", tidak_kembali="sum")
    hasil["persen_tidak_kembali"] = (hasil["tidak_kembali"] / hasil["jumlah_kejadian"] * 100).round(1)
    hasil.index = hasil.index.map({True: "Pindah akad", False: "Tetap di akad yang sama"})
    return hasil


@st.cache_data(show_spinner=False)
def hitung_retensi(df, cutoff, min_donatur):
    pertama = (
        df.sort_values(["id_donor", "tgl_donasi", "nominal"], ascending=[True, True, False])
        .drop_duplicates("id_donor", keep="first")[["id_donor", "program", "tgl_donasi"]]
        .rename(columns={"tgl_donasi": "tgl_pertama"})
    )
    tmp = df[["id_donor", "tgl_donasi"]].merge(pertama[["id_donor", "tgl_pertama"]], on="id_donor")
    kedua = tmp[tmp["tgl_donasi"] > tmp["tgl_pertama"]].groupby("id_donor")["tgl_donasi"].min()
    pertama["tgl_kedua"] = pertama["id_donor"].map(kedua)
    pertama["kembali"] = (pertama["tgl_kedua"] - pertama["tgl_pertama"]).dt.days <= 365

    lengkap = pertama[pertama["tgl_pertama"] <= cutoff - pd.Timedelta(days=365)]
    rata2 = lengkap["kembali"].mean() * 100

    tabel = lengkap.groupby("program")["kembali"].agg(donatur="size", kembali="sum")
    tabel = tabel[tabel["donatur"] >= min_donatur].copy()
    tabel["retention_pct"] = (tabel["kembali"] / tabel["donatur"] * 100).round(1)
    tabel["kategori"] = np.where(tabel["retention_pct"] > rata2, "Tinggi", "Cenderung sekali doang")
    tabel = tabel.sort_values("retention_pct", ascending=False).reset_index()
    return tabel, rata2, len(lengkap)


donor = hitung_donor(df, CUTOFF, AKTIF_HARI, CHURN_HARI)
prioritas, n_pool = hitung_prioritas(
    df, donor, MIN_DONASI, TOP_N, CS_PER_HARI, TELEPON_TOP, TANGGAL_MULAI, tuple(LIBUR)
)

# --------------------------------------------------------------------------
# Header + angka acuan (satu angka yang bisa dipercaya)
# --------------------------------------------------------------------------
st.title("📊 Dashboard Basis Donatur YMA")
st.caption(
    f"Data setelah cleaning · periode {df['tgl_donasi'].min():%d %b %Y} s.d. "
    f"{df['tgl_donasi'].max():%d %b %Y} · tanggal acuan {CUTOFF:%d %b %Y}"
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Jumlah baris data", rb(len(df)))
c2.metric("Transaksi (id unik)", rb(df["id_transaksi"].nunique()))
c3.metric("Donatur unik", rb(df["id_donor"].nunique()))
c4.metric("Total nominal", rupiah_singkat(df["nominal"].sum()), help=rupiah(df["nominal"].sum()))
lama = (df["tgl_donasi"].max() - df["tgl_donasi"].min()).days + 1
c5.metric("Rentang data", f"{rb(lama)} hari", help="Sekitar 6 tahun 10 bulan")

tab_ringkas, tab_status, tab_prioritas, tab_pola, tab_program, tab_asumsi = st.tabs(
    ["🏠 Ringkasan", "👥 Status Donatur", "🎯 Prioritas Follow-up",
     "🔍 Pola Perilaku", "📈 Retensi Program", "📝 Asumsi & Data"]
)

# ==========================================================================
# TAB 1: Ringkasan
# ==========================================================================
with tab_ringkas:
    st.subheader("Kondisi basis donatur saat ini")

    n_donor = len(donor)
    vc = donor["status"].value_counts().reindex(URUTAN_STATUS).fillna(0)
    satu = donor[donor["jumlah_donasi"] == 1]
    satu_hilang = satu[satu["hari_sejak_terakhir"] > AKTIF_HARI]

    st.info(
        f"**Ringkasan singkat.** YMA punya **{rb(n_donor)} donatur** dengan total donasi "
        f"**{rupiah_singkat(df['nominal'].sum())}**. Saat ini hanya **{persen(vc['Aktif'] / n_donor * 100)}** "
        f"yang masih aktif (donasi terakhir ≤ {AKTIF_HARI} hari), sedangkan "
        f"**{persen(vc['Churn'] / n_donor * 100)}** sudah churn. "
        f"Sebanyak **{persen(len(satu) / n_donor * 100)}** donatur hanya berdonasi satu kali, "
        f"dan {rb(len(satu_hilang))} di antaranya tidak kembali. "
        f"Karena segmen Churn terlalu lebar, tim difokuskan pada **{rb(len(prioritas))} donatur prioritas** "
        f"(tab Prioritas Follow-up)."
    )

    f1, f2 = st.columns([1, 3])
    tahun_pilihan = f1.multiselect(
        "Filter tahun", sorted(df["tahun"].unique()) if "tahun" in df else sorted(df["tgl_donasi"].dt.year.unique()),
        default=[], placeholder="Semua tahun",
    )
    d = df.copy()
    d["tahun_"] = d["tgl_donasi"].dt.year
    if tahun_pilihan:
        d = d[d["tahun_"].isin(tahun_pilihan)]
        f2.caption(f"Filter tahun hanya berlaku untuk grafik di bawah ini: "
                   f"{rb(len(d))} baris · {rupiah_singkat(d['nominal'].sum())}")

    kiri, kanan = st.columns(2)
    with kiri:
        bulanan = d.groupby(d["tgl_donasi"].dt.to_period("M").dt.to_timestamp())["nominal"].sum().reset_index()
        fig = px.area(bulanan, x="tgl_donasi", y="nominal", title="Total donasi per bulan",
                      color_discrete_sequence=[WARNA_UTAMA])
        fig.update_layout(xaxis_title=None, yaxis_title="Nominal (Rp)", margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with kanan:
        tahunan = d.groupby("tahun_").agg(nominal=("nominal", "sum"), donatur=("id_donor", "nunique")).reset_index()
        fig = px.bar(tahunan, x="tahun_", y="nominal", text=tahunan["nominal"].map(lambda v: f"{v / 1e9:.2f} M"),
                     title="Total donasi per tahun (miliar rupiah)", color_discrete_sequence=[WARNA_UTAMA])
        fig.update_layout(xaxis_title=None, yaxis_title="Nominal (Rp)", margin=dict(t=50, b=10),
                          xaxis=dict(type="category"))
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")
        st.caption("2026 baru berjalan sampai 23 Oktober, jadi belum setahun penuh.")

    kiri, kanan = st.columns(2)
    with kiri:
        akad = d.groupby("akad").agg(donasi=("nominal", "size"), nominal=("nominal", "sum")).reset_index()
        metrik = st.radio("Urutkan akad berdasarkan", ["nominal", "donasi"], horizontal=True,
                          format_func=lambda x: "Total nominal" if x == "nominal" else "Jumlah donasi")
        akad = akad.sort_values(metrik)
        fig = px.bar(akad, x=metrik, y="akad", orientation="h", title="Donasi per akad",
                     color_discrete_sequence=[WARNA_UTAMA])
        fig.update_layout(yaxis_title=None, xaxis_title=None, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Zakat terbesar dari sisi uang, infaq sedekah terbanyak dari sisi jumlah donasi.")
    with kanan:
        prog = (d.groupby("program").agg(donasi=("nominal", "size"), nominal=("nominal", "sum"))
                .sort_values("nominal", ascending=False).head(10).sort_values("nominal").reset_index())
        fig = px.bar(prog, x="nominal", y="program", orientation="h",
                     title="10 program dengan nominal terbesar", color_discrete_sequence=[WARNA_UTAMA])
        fig.update_layout(yaxis_title=None, xaxis_title=None, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")

# ==========================================================================
# TAB 2: Status donatur
# ==========================================================================
with tab_status:
    st.subheader("Status donatur: Aktif, Berisiko, Churn")
    st.caption(
        f"Aktif: donasi terakhir ≤ {AKTIF_HARI} hari · Berisiko: {AKTIF_HARI + 1}–{CHURN_HARI} hari · "
        f"Churn: > {CHURN_HARI} hari sebelum {CUTOFF:%d %b %Y}"
    )

    ringkas = (
        donor.groupby("status")
        .agg(jumlah_donatur=("jumlah_donasi", "size"), total_nominal=("total_nominal", "sum"),
             rata2_donasi=("jumlah_donasi", "mean"))
        .reindex(URUTAN_STATUS)
    )
    ringkas["persen"] = ringkas["jumlah_donatur"] / n_donor * 100

    k1, k2, k3 = st.columns(3)
    for kol, s in zip((k1, k2, k3), URUTAN_STATUS):
        kol.metric(f"Donatur {s}", rb(ringkas.loc[s, "jumlah_donatur"]),
                   f"{persen(ringkas.loc[s, 'persen'])} dari seluruh donatur", delta_color="off")

    kiri, kanan = st.columns(2)
    with kiri:
        fig = px.pie(ringkas.reset_index(), names="status", values="jumlah_donatur", hole=0.55,
                     color="status", color_discrete_map=WARNA_STATUS, title="Komposisi donatur menurut status",
                     category_orders={"status": URUTAN_STATUS})
        fig.update_traces(textinfo="percent+label")
        fig.update_layout(showlegend=False, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with kanan:
        fig = px.bar(ringkas.reset_index(), x="status", y="total_nominal", color="status",
                     color_discrete_map=WARNA_STATUS, title="Total donasi sepanjang waktu menurut status",
                     category_orders={"status": URUTAN_STATUS},
                     text=ringkas["total_nominal"].map(lambda v: f"{v / 1e9:.2f} M").values)
        fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title="Nominal (Rp)", margin=dict(t=50, b=10))
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Hampir semua donatur sudah lama tidak kembali**, sebagian karena data mencakup hampir 7 tahun. "
                "Segmen Churn terlalu lebar untuk dikerjakan sekaligus, sehingga dibuat daftar prioritas.")

    if "segmen" in df.columns:
        st.markdown("#### Segmen RFM (dari dataset)")
        seg = (
            df.drop_duplicates("id_donor")
            .groupby("segmen")
            .agg(donatur=("id_donor", "size"), rata2_skor=("skor_rfm", "mean"))
            .sort_values("donatur", ascending=False).reset_index()
        )
        total_seg = df.groupby("segmen")["nominal"].sum().rename("total_nominal").reset_index()
        seg = seg.merge(total_seg, on="segmen")
        a, b = st.columns(2)
        with a:
            fig = px.bar(seg.sort_values("donatur"), x="donatur", y="segmen", orientation="h",
                         title="Jumlah donatur per segmen RFM", color_discrete_sequence=[WARNA_UTAMA])
            fig.update_layout(yaxis_title=None, xaxis_title=None, margin=dict(t=50, b=10))
            st.plotly_chart(fig, width="stretch")
        with b:
            seg_tampil = seg.copy()
            seg_tampil["rata2_skor"] = seg_tampil["rata2_skor"].round(0).astype(int)
            seg_tampil["total_nominal"] = seg_tampil["total_nominal"].map(rupiah)
            seg_tampil.columns = ["Segmen", "Donatur", "Rata-rata skor RFM", "Total nominal"]
            st.dataframe(seg_tampil, hide_index=True, width="stretch")
        st.caption("Kolom `segmen` dan `skor_rfm` dibaca langsung dari dataset, "
                   "tidak dihitung ulang oleh dashboard ini.")

# ==========================================================================
# TAB 3: Prioritas follow-up
# ==========================================================================
with tab_prioritas:
    st.subheader("Daftar prioritas follow-up")

    if prioritas.empty:
        st.warning("Tidak ada donatur yang memenuhi syarat dengan asumsi saat ini.")
    else:
        st.caption(
            f"Syarat masuk: status Berisiko/Churn dan minimal {MIN_DONASI}x donasi → "
            f"**{rb(n_pool)} donatur memenuhi syarat**, diambil {rb(len(prioritas))} dengan skor tertinggi. "
            "Skor 0–100 = rata-rata peringkat Recency, Frequency, dan Monetary."
        )
        per_hari = prioritas.groupby("tanggal_kontak").size()
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Donatur di daftar", rb(len(prioritas)))
        p2.metric("Via telepon", rb((prioritas["channel"] == "Telepon").sum()))
        p3.metric("Via WA personal", rb((prioritas["channel"] == "WA personal").sum()))
        p4.metric("Hari kerja", f"{len(per_hari)} hari",
                  f"{prioritas['tanggal_kontak'].min():%d %b} – {prioritas['tanggal_kontak'].max():%d %b %Y}",
                  delta_color="off")

        # ---- Aksi minggu ini
        st.markdown("#### Aksi yang dijalankan per minggu")
        mingguan = prioritas.groupby("minggu_ke").agg(
            donatur=("id_donor", "size"),
            telepon=("channel", lambda s: (s == "Telepon").sum()),
            wa=("channel", lambda s: (s == "WA personal").sum()),
            mulai=("tanggal_kontak", "min"),
            selesai=("tanggal_kontak", "max"),
            skor_tertinggi=("skor", "max"),
            skor_terendah=("skor", "min"),
        ).reset_index()
        aksi = pd.DataFrame({
            "Minggu": "Minggu " + mingguan["minggu_ke"].astype(str),
            "Tanggal": mingguan["mulai"].dt.strftime("%d %b") + " – " + mingguan["selesai"].dt.strftime("%d %b %Y"),
            "Aksi": "Hubungi donatur prioritas (" + mingguan["telepon"].astype(str) + " telepon, "
                    + mingguan["wa"].astype(str) + " WA personal)",
            "Jumlah donatur": mingguan["donatur"],
            "Rentang skor": mingguan["skor_tertinggi"].astype(str) + " – " + mingguan["skor_terendah"].astype(str),
            "Penanggung jawab": "Tim CS",
        })
        st.dataframe(aksi, hide_index=True, width="stretch")
        st.caption("Kolom *Penanggung jawab* masih placeholder. Isi nama PIC sesuai keputusan tim YMA.")

        # ---- Grafik
        a, b = st.columns(2)
        with a:
            h = per_hari.reset_index(name="donatur")
            fig = px.bar(h, x="tanggal_kontak", y="donatur", title="Beban kontak per hari kerja",
                         color_discrete_sequence=[WARNA_UTAMA])
            fig.add_hline(y=CS_PER_HARI, line_dash="dash", line_color="#D6543F",
                          annotation_text=f"Kapasitas CS ({CS_PER_HARI})")
            fig.update_layout(xaxis_title=None, yaxis_title="Donatur", margin=dict(t=50, b=10))
            st.plotly_chart(fig, width="stretch")
        with b:
            sp = prioritas["status"].value_counts().reindex(["Berisiko", "Churn"]).dropna().reset_index()
            sp.columns = ["status", "donatur"]
            fig = px.pie(sp, names="status", values="donatur", hole=0.55, color="status",
                         color_discrete_map=WARNA_STATUS, title="Status donatur di daftar prioritas")
            fig.update_traces(textinfo="percent+value")
            fig.update_layout(margin=dict(t=50, b=10))
            st.plotly_chart(fig, width="stretch")

        # ---- Tabel + filter + unduh
        st.markdown("#### Daftar lengkap")
        f1, f2, f3 = st.columns(3)
        f_channel = f1.multiselect("Channel", ["Telepon", "WA personal"], default=["Telepon", "WA personal"])
        f_minggu = f2.multiselect("Minggu", sorted(prioritas["minggu_ke"].unique()), default=[],
                                  placeholder="Semua minggu")
        f_cari = f3.text_input("Cari id_donor / program terakhir")

        t = prioritas[prioritas["channel"].isin(f_channel)]
        if f_minggu:
            t = t[t["minggu_ke"].isin(f_minggu)]
        if f_cari:
            m = t["id_donor"].str.contains(f_cari, case=False) | t["program_terakhir"].str.contains(f_cari, case=False, na=False)
            t = t[m]

        tampil = t[["prioritas", "id_donor", "skor", "status", "channel", "tanggal_kontak",
                    "program_terakhir", "jumlah_donasi", "total_nominal", "hari_sejak_terakhir", "alasan"]].copy()
        tampil["tanggal_kontak"] = tampil["tanggal_kontak"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            tampil, hide_index=True, width="stretch", height=420,
            column_config={
                "total_nominal": st.column_config.NumberColumn("total_nominal", format="Rp%d"),
                "skor": st.column_config.ProgressColumn("skor", min_value=0, max_value=100, format="%.1f"),
            },
        )
        st.caption(f"Menampilkan {rb(len(tampil))} dari {rb(len(prioritas))} donatur.")

        unduh = prioritas[["id_donor", "prioritas", "skor", "channel", "tanggal_kontak", "alasan"]].copy()
        unduh["tanggal_kontak"] = unduh["tanggal_kontak"].dt.strftime("%Y-%m-%d")
        st.download_button(
            "⬇️ Unduh daftar prioritas (CSV)",
            unduh.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
            file_name="list_prioritas_donatur.csv",
            mime="text/csv",
        )
        st.warning(
            "**Perlu dicek sebelum dihubungi:** donatur teratas punya puluhan sampai ratusan donasi. "
            "Bisa jadi akun gabungan, bukan satu orang. Konfirmasikan ke YMA."
        )

# ==========================================================================
# TAB 4: Pola perilaku
# ==========================================================================
with tab_pola:
    st.subheader("Pola perilaku donatur")

    # --- 9.1 Ramadan
    per, hanya, lewat_2026 = hitung_ramadan(df, donor, CUTOFF)
    st.markdown("#### 1. Donatur yang hanya berdonasi saat Ramadan")
    r1, r2, r3 = st.columns(3)
    r1.metric("Donatur hanya-Ramadan", rb(len(hanya)), f"{persen(len(hanya) / len(per) * 100)} dari semua donatur",
              delta_color="off")
    r2.metric("Total nominal mereka", rupiah_singkat(hanya["total"].sum()),
              f"{persen(hanya['total'].sum() / per['total'].sum() * 100)} dari total", delta_color="off")
    r3.metric("Tidak muncul di Ramadan 2026", rb(len(lewat_2026)), "kandidat kampanye pengingat", delta_color="off")
    st.caption(
        f"Hanya {rb((hanya['ramadan_berbeda'] >= 2).sum())} donatur yang muncul di dua Ramadan atau lebih; "
        f"{rb((hanya['ramadan_berbeda'] == 1).sum())} hanya muncul di satu Ramadan. "
        "Tanggal Ramadan ditulis manual di kode (konstanta `RAMADAN`), perlu dicek dengan kalender."
    )

    st.divider()

    # --- 9.2 Donasi sekali
    st.markdown("#### 2. Donatur yang berdonasi satu kali lalu tidak kembali")
    satu = donor[donor["jumlah_donasi"] == 1]
    satu_hilang = satu[satu["hari_sejak_terakhir"] > AKTIF_HARI]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Donasi satu kali (semua)", rb(len(satu)), f"{persen(len(satu) / len(donor) * 100)} dari donatur",
              delta_color="off")
    s2.metric(f"Sudah > {AKTIF_HARI} hari (hilang)", rb(len(satu_hilang)),
              f"{persen(len(satu_hilang) / len(donor) * 100)} dari donatur", delta_color="off")
    s3.metric("Total nominal mereka", rupiah_singkat(satu_hilang["total_nominal"].sum()),
              f"{persen(satu_hilang['total_nominal'].sum() / donor['total_nominal'].sum() * 100)} dari total",
              delta_color="off")
    s4.metric("Nilai tengah per donatur", rupiah(satu_hilang["total_nominal"].median()))

    a, b = st.columns(2)
    with a:
        per_th = satu_hilang["donasi_terakhir"].dt.year.value_counts().sort_index().reset_index()
        per_th.columns = ["tahun", "donatur"]
        fig = px.bar(per_th, x="tahun", y="donatur", text="donatur", title="Donatur hilang menurut tahun donasinya",
                     color_discrete_sequence=[WARNA_UTAMA])
        fig.update_layout(xaxis=dict(type="category"), xaxis_title=None, margin=dict(t=50, b=10))
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")
    with b:
        top5 = (df[df["id_donor"].isin(satu_hilang.index)]["program"].value_counts().head(5)
                .sort_values().reset_index())
        top5.columns = ["program", "donasi"]
        fig = px.bar(top5, x="donasi", y="program", orientation="h",
                     title="5 program terbanyak pada donasi tunggal yang hilang",
                     color_discrete_sequence=[WARNA_UTAMA])
        fig.update_layout(yaxis_title=None, xaxis_title=None, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    st.divider()

    # --- 9.3 Pindah akad
    st.markdown("#### 3. Donatur yang pindah akad")
    pa = hitung_pindah_akad(df, CUTOFF, AKTIF_HARI)
    a, b = st.columns([1, 1])
    with a:
        pa_plot = pa.reset_index(names="kelompok")
        fig = px.bar(pa_plot, x="kelompok", y="persen_tidak_kembali",
                     text=pa_plot["persen_tidak_kembali"].map(lambda v: f"{v:.1f}%"),
                     title=f"% donatur tidak kembali dalam {AKTIF_HARI} hari",
                     color_discrete_sequence=[WARNA_UTAMA])
        fig.update_layout(xaxis_title=None, yaxis_title="%", margin=dict(t=50, b=10))
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")
    with b:
        tampil = pa.reset_index()
        tampil.columns = ["Kelompok", "Jumlah kejadian", "Tidak kembali", "% tidak kembali"]
        st.dataframe(tampil, hide_index=True, width="stretch")
        if len(pa) == 2:
            rasio = pa.loc["Pindah akad", "persen_tidak_kembali"] / pa.loc["Tetap di akad yang sama", "persen_tidak_kembali"]
            st.markdown(f"Donatur yang pindah akad **{rasio:.1f}x lebih sering** tidak kembali.")
        st.caption("Ini hubungan, bukan sebab-akibat. Belum bisa disimpulkan bahwa pindah akad membuat donatur pergi.")

# ==========================================================================
# TAB 5: Retensi program
# ==========================================================================
with tab_program:
    st.subheader("Retensi donatur baru per program")
    st.caption(
        "Retensi = persen donatur yang berdonasi lagi dalam 365 hari setelah donasi pertamanya. "
        "Program dihitung dari program donasi pertama; hanya donatur yang pertama kali berdonasi "
        "paling lambat 365 hari sebelum tanggal acuan yang ikut dihitung."
    )
    tabel, rata2, n_lengkap = hitung_retensi(df, CUTOFF, MIN_DONATUR_PROGRAM)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Retensi rata-rata", persen(rata2), f"dari {rb(n_lengkap)} donatur", delta_color="off")
    m2.metric("Program dibandingkan", len(tabel))
    m3.metric("Di atas rata-rata", int((tabel["kategori"] == "Tinggi").sum()))
    m4.metric("Cenderung sekali doang", int((tabel["kategori"] == "Cenderung sekali doang").sum()))

    if tabel.empty:
        st.warning("Tidak ada program yang memenuhi batas minimal donatur.")
    else:
        pilih = st.radio("Tampilkan", ["Semua", "Tinggi", "Cenderung sekali doang"], horizontal=True)
        t = tabel if pilih == "Semua" else tabel[tabel["kategori"] == pilih]
        fig = px.bar(
            t.sort_values("retention_pct"), x="retention_pct", y="program", orientation="h",
            color="kategori", color_discrete_map={"Tinggi": "#2E9E6B", "Cenderung sekali doang": "#D6543F"},
            title="Retensi 365 hari per program", hover_data=["donatur", "kembali"],
        )
        fig.add_vline(x=rata2, line_dash="dash", line_color="#444",
                      annotation_text=f"Rata-rata {rata2:.1f}%", annotation_position="top")
        fig.update_layout(height=max(380, 24 * len(t) + 120), yaxis_title=None, xaxis_title="Retensi (%)",
                          legend_title=None, margin=dict(t=60, b=10))
        st.plotly_chart(fig, width="stretch")

        st.dataframe(
            t.rename(columns={"program": "Program", "donatur": "Donatur baru", "kembali": "Kembali ≤365 hari",
                              "retention_pct": "Retensi (%)", "kategori": "Kategori"}),
            hide_index=True, width="stretch",
        )
        st.caption("Nama program masih ada yang ditulis berbeda untuk hal yang mirip "
                   "(contoh: `Zakat Maal` dan `Zakat Harta (Maal)`), sehingga angkanya bisa terpecah.")

# ==========================================================================
# TAB 6: Asumsi & data
# ==========================================================================
with tab_asumsi:
    st.subheader("Asumsi, definisi, dan catatan data")

    asumsi = pd.DataFrame([
        ["Tanggal acuan (cutoff)", f"{CUTOFF:%d %b %Y}", "Tidak"],
        ["Donatur Aktif", f"Donasi terakhir ≤ {AKTIF_HARI} hari sebelum cutoff", "Ya"],
        ["Donatur Berisiko", f"Donasi terakhir {AKTIF_HARI + 1}–{CHURN_HARI} hari sebelum cutoff", "Ya"],
        ["Donatur Churn", f"Donasi terakhir > {CHURN_HARI} hari sebelum cutoff", "Ya"],
        ["Masuk daftar prioritas", f"Status Berisiko/Churn dan minimal {MIN_DONASI}x donasi", "Ya"],
        ["Skor prioritas (0–100)", "Rata-rata peringkat persen Recency, Frequency, Monetary di antara donatur yang memenuhi syarat", "Tidak"],
        ["Ukuran daftar prioritas", f"Top {rb(TOP_N)}", "Ya"],
        ["Kapasitas follow-up CS", f"{CS_PER_HARI} donatur per hari kerja (Senin–Jumat)", "Ya"],
        ["Channel", f"Prioritas 1–{TELEPON_TOP}: Telepon; sisanya WA personal", "Ya"],
        ["Tanggal mulai kontak", f"{TANGGAL_MULAI:%d %b %Y}; libur dilewati: {', '.join(LIBUR) or '-'}", "Ya"],
        ["Program dibandingkan (retensi)", f"Hanya program dengan ≥ {MIN_DONATUR_PROGRAM} donatur pertama", "Ya"],
    ], columns=["Asumsi", "Nilai", "Perlu konfirmasi YMA?"])
    st.dataframe(asumsi, hide_index=True, width="stretch")
    st.caption("Ubah angka lewat sidebar; seluruh dashboard ikut berubah.")

    st.markdown("#### Cleaning yang sudah diterapkan pada dataset")
    cleaning = pd.DataFrame([
        ["Data mentah", "72.284", "69.899", "21.909", "Rp13.551.471.247"],
        ["Setelah membuang baris bermasalah", "71.624", "69.260", "21.823", "Rp13.323.533.312"],
        ["Setelah membuang baris identik (data akhir)", "69.800", "67.589", "21.823", "Rp13.135.480.995"],
    ], columns=["Tahap", "Baris", "Transaksi unik", "Donatur unik", "Total nominal"])
    st.dataframe(cleaning, hide_index=True, width="stretch")
    st.markdown(
        "- Program kosong atau berisi `_*_`, akad kosong, dan nominal di bawah Rp1.000 dibuang.\n"
        "- Penulisan akad dirapikan (huruf kecil; semua zakat → `zakat`; `sedekah` → `infaq sedekah`).\n"
        "- Baris dengan donatur, tanggal, nominal, program, dan akad yang sama hanya disisakan satu "
        "(asumsi; sebagian bisa jadi donasi berulang yang sah, misalnya zakat fitrah beberapa anggota keluarga).\n"
        "- Tabel di atas adalah catatan dari notebook, bukan dihitung ulang oleh dashboard."
    )

    st.markdown("#### Pemeriksaan dataset yang dimuat")
    cek = pd.DataFrame({
        "Pemeriksaan": ["Baris", "id_transaksi kosong", "id_donor kosong", "Nominal < Rp1.000",
                        "Program kosong", "Akad kosong", "Duplikat (donor, nominal, akad, program, tanggal)"],
        "Jumlah": [
            len(df), df["id_transaksi"].isna().sum(), df["id_donor"].isna().sum(), (df["nominal"] < 1000).sum(),
            (df["program"].isin(["", "nan", "_*_"])).sum(), (df["akad"].isin(["", "nan"])).sum(),
            df.duplicated(subset=["id_donor", "nominal", "akad", "program", "tgl_donasi"]).sum(),
        ],
    })
    cek["Jumlah"] = cek["Jumlah"].map(rb)
    st.dataframe(cek, hide_index=True, width="stretch")

    with st.expander("Pratinjau data"):
        st.dataframe(df.head(200), width="stretch")
