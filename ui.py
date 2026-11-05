"""Shared presentation components. Business rules live in the page scripts."""

from html import escape
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent

_ICONS = {
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 11h18m-13 5h2m4 0h2"/>',
    "upload": '<path d="M12 16V3m-5 5 5-5 5 5M4 16v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
    "download": '<path d="M12 3v13m-5-5 5 5 5-5M4 16v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
    "shield": '<path d="m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6Z"/><path d="m8 12 3 3 5-6"/>',
    "document": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/><path d="M14 2v6h6M8 13h8M8 17h5"/>',
    "arrow": '<path d="M4 12h16m-6-6 6 6-6 6"/>',
    "check": '<path d="m5 12 4 4L19 6"/>',
}


def icon(name: str) -> str:
    return (
        '<svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.6" '
        'stroke-linecap="round" stroke-linejoin="round">'
        + _ICONS[name]
        + "</svg>"
    )


def _stylesheet() -> str:
    return (ROOT / "assets" / "theme.css").read_text(encoding="utf-8")


def apply_theme() -> None:
    st.markdown(f"<style>{_stylesheet()}</style>", unsafe_allow_html=True)
    st.logo(str(ROOT / "LOGO.png"), size="large", icon_image=str(ROOT / "Logom.png"))


def render_sidebar(active: str, *, user: str | None = None, period: str | None = None) -> None:
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand"><span>EXPENSYA</span>'
            '<strong>Justificatifs Manager<span class="brand-dot">.</span></strong>'
            '<p>Votre espace de gestion des missions</p></div>'
            '<div class="nav-caption">ESPACE DE TRAVAIL</div>',
            unsafe_allow_html=True,
        )
        navigation = (
            ("home", "home.py", "Accueil & connexion", ":material/grid_view:"),
            ("missions", "pages/Justificatifs local.py", "Dossiers missions", ":material/folder_open:"),
            ("upload", "pages/upload.py", "Espace admin", ":material/admin_panel_settings:"),
        )
        for name, page, label, symbol in navigation:
            with st.container(key="nav_active" if name == active else f"nav_{name}"):
                st.page_link(page, label=label, icon=symbol, use_container_width=True)
        if user:
            initials = "".join(part[0] for part in str(user).split()[:2]).upper()
            st.markdown(
                '<div class="sidebar-account"><div class="account-avatar">'
                + escape(initials)
                + '</div><div class="account-copy"><strong>'
                + escape(str(user))
                + '</strong><span><i class="status-dot"></i> Session active</span></div></div>',
                unsafe_allow_html=True,
            )
        if period:
            st.markdown(
                '<div class="sidebar-period"><span>PÉRIODE EXPENSYA</span><strong>'
                + escape(str(period))
                + "</strong></div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="sidebar-note">'
            + icon("shield")
            + '<div><strong>Un espace dédié à vos missions</strong>'
            '<p>Rapports, pièces et exports réunis au même endroit.</p></div></div>',
            unsafe_allow_html=True,
        )


def render_page_header(eyebrow: str, title: str, description: str, *, badge: str = "ESPACE CLIENT") -> None:
    st.markdown(
        '<header class="page-header"><div><div class="eyebrow">'
        + escape(eyebrow)
        + '</div><h1>'
        + escape(title)
        + '</h1><p>'
        + escape(description)
        + '</p></div><span class="header-badge"><i class="status-dot"></i>'
        + escape(badge)
        + "</span></header>",
        unsafe_allow_html=True,
    )


def render_section(number: str, title: str, description: str, name: str = "folder") -> None:
    st.markdown(
        '<div class="section-heading"><div class="section-icon">'
        + icon(name)
        + '</div><div><span class="eyebrow">'
        + escape(number)
        + '</span><h2>'
        + escape(title)
        + '</h2><p>'
        + escape(description)
        + "</p></div></div>",
        unsafe_allow_html=True,
    )


def render_login_intro() -> None:
    st.markdown(
        '<section class="login-hero"><div class="hero-topline"><span class="hero-monogram">A<span>+</span></span>'
        '<span>ADVENT+ AFRICA<br><small>EXPENSYA · ESPACE CLIENT</small></span></div>'
        '<div class="hero-content"><div class="hero-eyebrow"><span></span> LA GESTION, EN TOUTE CLARTÉ</div>'
        '<h1>Vos missions.<br>Vos justificatifs.<br><em>Tout simplement.</em></h1>'
        '<p class="hero-description">Retrouvez vos dépenses, organisez vos pièces et préparez vos dossiers '
        'missions dans un seul espace.</p>'
        '<div class="hero-features"><div><span>'
        + icon("folder")
        + '</span><div><strong>Des dossiers organisés</strong><p>Vos pièces classées par mission et collaborateur.</p></div></div>'
        '<div><span>'
        + icon("calendar")
        + '</span><div><strong>Une vue claire de vos dépenses</strong><p>Votre calendrier et vos justificatifs, jour après jour.</p></div></div>'
        '<div><span>'
        + icon("download")
        + '</span><div><strong>Des exports prêts à partager</strong><p>Récupérez vos dossiers en quelques clics.</p></div></div></div></div>'
        '<div class="hero-bottom"><span>CONÇU POUR VOTRE QUOTIDIEN</span><span>ADVENT<span class="hero-plus">+</span></span></div></section>',
        unsafe_allow_html=True,
    )


def render_login_heading() -> None:
    st.markdown(
        '<div class="login-heading"><span class="login-lock">'
        + icon("shield")
        + '</span><div class="eyebrow">BIENVENUE DANS VOTRE ESPACE</div>'
        '<h2>Connectez-vous.</h2><p>Choisissez votre période et renseignez vos identifiants pour accéder à vos missions.</p></div>',
        unsafe_allow_html=True,
    )


def render_upload_card(number: str, title: str, description: str, name: str = "document") -> None:
    st.markdown(
        '<div class="upload-card-heading"><span class="upload-card-icon">'
        + icon(name)
        + '</span><span class="upload-card-number">'
        + escape(number)
        + '</span><h3>'
        + escape(title)
        + '</h3><p>'
        + escape(description)
        + "</p></div>",
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        '<footer class="app-footer"><span><strong>ADVENT+</strong> AFRICA '
        '<span class="footer-separator">/</span> Justificatifs Manager</span>'
        '<span>OneDrive & Expensya <span class="footer-separator">·</span> Espace client</span></footer>',
        unsafe_allow_html=True,
    )
