"""Shared Streamlit shell for the CM4607 research dashboard."""

import streamlit as st

from dashboard.pages import experimental_results, findings, genetic_algorithm, machine_learning, overview, simulation
from dashboard.services.results import ROOT, DataError, load_experiment, read_registry


@st.cache_data(show_spinner=False)
def _cached_experiment(version, signature):
    return load_experiment(version)


def main():
    st.set_page_config(page_title="EV charging research | CM4607", layout="wide", initial_sidebar_state="auto")
    st.html((ROOT / "dashboard/assets/theme.css").read_text(encoding="utf-8"))
    st.sidebar.html('<div class="sidebar-identity"><strong>EV Charging Research</strong>'
                    '<small>CM4607 · Computational Intelligence</small></div>')
    try:
        versions = read_registry()
        available = [version for version in versions if not version.missing_files()]
        if not available:
            missing = {path.name for version in versions for path in version.missing_files()}
            detail = f" Required files include {', '.join(sorted(missing)[:6])}." if missing else ""
            raise DataError(f"No complete experiment version is available.{detail}")
        if len(available) > 1:
            with st.sidebar:
                version = st.selectbox("Base archive", available, format_func=lambda item: item.label)
        else:
            version = available[0]
        data = _cached_experiment(version, version.signature())
    except (DataError, OSError) as error:
        st.title("EV charging research")
        st.error(f"Saved results are unavailable. {error}")
        st.caption("Restore the archived results and frozen artifacts listed in dashboard/assets/registry.json.")
        return

    st.sidebar.caption(f"Base archive · {version.label}")
    st.sidebar.caption("Choose the evaluation suite on Experimental Results. Live forms choose their forecast provider separately.")
    results_page = st.Page(lambda: experimental_results.show(data), title="Experimental Results",
                           icon=":material/analytics:", url_path="experimental_results")
    pages = [
        st.Page(lambda: overview.show(data, results_page), title="Research Overview", icon=":material/dashboard:", default=True),
        st.Page(lambda: simulation.show(data),
                title="Charging Station Simulation", icon=":material/ev_station:", url_path="simulation"),
        st.Page(lambda: machine_learning.show(data),
                title="Machine Learning", icon=":material/query_stats:", url_path="machine_learning"),
        st.Page(lambda: genetic_algorithm.show(data),
                title="Genetic Algorithm", icon=":material/account_tree:", url_path="genetic_algorithm"),
        results_page,
        st.Page(lambda: findings.show(data), title="Research Findings", icon=":material/insights:", url_path="research_findings"),
    ]
    active = st.navigation(pages, position="hidden")
    for page in pages:
        st.sidebar.page_link(page)
    active.run()


if __name__ == "__main__":
    main()
