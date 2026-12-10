"""Calculation layer of the Streamlit app: models, scoring, specification checks, optimizer,
physics and the remote-compute dispatch. Nothing in this package imports ``views`` or the
``streamlit_app`` entry script, so every module can be imported from a test, a notebook or a
Modal container without building a page."""
