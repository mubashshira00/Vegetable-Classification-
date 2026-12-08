# Vegetable Classification – HOG+SVM vs CNN (Streamlit)

## Folder layout
```
vegetable_app/
├── app.py
├── requirements.txt
├── .gitattributes
└── models/
    ├── hog_svm_model.pkl     <- your hog_svm_model_1.pkl (either name works)
    └── cnn_model.keras
```

## Run locally
```bash
python -m venv venv && source venv/bin/activate     # Python 3.10 - 3.12
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
The SVM file is ~160 MB, above GitHub's 100 MB limit, so use Git LFS:
```bash
git lfs install
git init && git add .gitattributes app.py requirements.txt models
git commit -m "vegetable app"
git remote add origin <your-repo-url> && git push -u origin main
```
Then on share.streamlit.io choose the repo, main file `app.py`, Python 3.11 or 3.12, and deploy.
If the app runs out of memory (free tier is limited), deploy on Hugging Face Spaces instead.

## Important
`scikit-learn==1.6.1` is pinned because the SVM was saved with that version.
