# Neon Recycle frontend integration

This project now contains the Neon Recycle frontend inside the `frontend` directory. The frontend was cloned from:

https://github.com/CoderShibu/neon-recycle

What I did
- Cloned the repo into `./frontend`
- Installed npm dependencies
- Built production assets (`frontend/dist`)

How to run the frontend locally (Windows PowerShell)

1. Start a static server that serves the built files:

```powershell
# from project root
cd .\"Waste-Recognition-using-Pics-main"\frontend
# preview serves `dist` (vite) on default 4173
npm run preview
```

This will serve the built frontend at http://localhost:4173 (or another port if busy). Open that URL in a browser.

Alternative: serve `dist/` using Python's simple HTTP server on port 5000:

```powershell
cd .\"Waste-Recognition-using-Pics-main"\frontend\dist
python -m http.server 5000
```

Then open http://localhost:5000

Embedding into the Streamlit app
- If you want to embed the frontend inside Streamlit, run one of the static servers above and then add an iframe or use `st.components.v1.iframe("http://localhost:4173")` in your Streamlit code (for example add a new page `frontend_embed.py`).

Next steps I can take for you
- Create a `frontend_embed.py` Streamlit page that automatically opens an iframe to the running frontend (requires the frontend server to be running).
- Add a PowerShell script to start both servers (frontend preview + Streamlit) concurrently.
- Move or copy configuration to integrate authentication or API endpoints.

Tell me which integration you prefer and I will implement it.
