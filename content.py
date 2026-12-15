"""
content.py - the TEXT shown on the About and Team pages.
Edit the text here (no HTML knowledge needed). Content is taken from the
EDI 1 mid-sem review presentation.
"""

GROUP = {
    "number": 9,
    "division": "A",
    "department": "Department of Engineering, Science and Humanities",
    "college": "Vishwakarma Institute of Technology, Pune",
}

GUIDE = {"name": "Dr. Smita Bhagwat", "initials": "SB", "role": "Project Guide"}

# role = PLACEHOLDER: edit to your real responsibilities.
TEAM_MEMBERS = [
    {"name": "Anuj Rajgure",   "prn": "12614396", "initials": "AR", "role": "Role to be added"},
    {"name": "Anuj Barsale",   "prn": "12612098", "initials": "AB", "role": "Role to be added"},
    {"name": "Anuj Kadu",      "prn": "12613017", "initials": "AK", "role": "Role to be added"},
    {"name": "Anushka Polawar", "prn": "12610454", "initials": "AP", "role": "Role to be added"},
]

OBJECTIVES = [
    (1, "Prepare MRI images", "Organise and preprocess the dataset for model training and evaluation."),
    (2, "Build a classification model", "Classify brain MRI images into tumor-present or tumor-absent."),
    (3, "Use attention-based feature fusion", "Explore multi-path attention and cross-gating to combine useful image features."),
    (4, "Apply gate consistency loss", "Encourage stable and consistent gating behaviour during training."),
    (5, "Explain model predictions", "Use visual explanation methods to show which image regions influence predictions."),
    (6, "Evaluate the prototype", "Assess performance with suitable evaluation metrics and discuss limitations."),
]

METHODOLOGY = [
    ("Dataset collection", "Obtain suitable public brain MRI images; organise images and labels."),
    ("Image preprocessing", "Resize, normalize and prepare train / validation / test splits."),
    ("Multi-path feature extraction", "Use multiple CNN paths to learn complementary features."),
    ("Cross-gated attention fusion", "Combine and weight useful information from the different paths."),
    ("Gate consistency loss", "Encourage consistent gating behaviour during training."),
    ("Classification", "Predict tumor-present or tumor-absent from the fused representation."),
    ("Explainability", "Use Grad-CAM (or LIME) to show the image regions that contributed to the prediction."),
    ("Evaluation", "Measure accuracy, precision, recall and F1-score; inspect errors."),
]

PAPERS = [
    dict(title="Hybrid model integration with explainable AI for brain tumor diagnosis: a unified approach to MRI analysis and prediction",
         authors="D. Vamsidhar, P. Desai, S. Joshi, S. Kolhar, N. Deshpande, S. Gite",
         venue="Scientific Reports, Vol. 15", date="July 2025",
         summary="Combines ViT with classical classifiers and parallel ResNet101 + Xception feature paths; uses LIME to explain predictions.",
         remark="Main reference combining multi-path learning with explainability."),
    dict(title="Deep learning driven interpretable and informed decision making model for brain tumour prediction using explainable AI",
         authors="K. M. Adnan, T. M. Ghazal, M. Saleem, M. S. Farooq, C. Y. Yeun",
         venue="Scientific Reports, Vol. 15, Art. 19223", date="June 2025",
         summary="Applies deep learning to brain-tumor prediction and adds explainability to make decisions more interpretable.",
         remark="LIME and Grad-CAM for MRI predictions."),
    dict(title="A hybrid explainable model based on advanced machine learning and deep learning models for classifying brain tumors using MRI images",
         authors="M. Nahiduzzaman et al.",
         venue="Scientific Reports", date="January 2025",
         summary="Parallel depthwise-separable CNN paths with ridge-regression ELM classification and SHAP-based interpretation.",
         remark="Parallel CNN design with interpretability."),
    dict(title="A global-local parallel dual-branch deep learning model with attention-enhanced feature fusion for brain tumor MRI classification",
         authors="Z. Li, X. Zhou",
         venue="Computers, Materials & Continua, Vol. 83, No. 1, pp. 739-760", date="2025",
         summary="Global branch (ResNet50 + MHSA) and local branch (VGG16), fused using attention.",
         remark="Closest cited multi-path attention-fusion design."),
    dict(title="CNN-ViT fusion with adaptive attention gate for brain tumor MRI classification: a hybrid deep learning model",
         authors="S. I. Hasnain, M. Faris, H. S. Y. Tirmizi, R. Khowaja, H. Israr",
         venue="arXiv preprint 2604.23137 (not peer-reviewed)", date="April 2026",
         summary="Joins CNN and MobileViT branches through an Adaptive Attention Gate and examines gate activations.",
         remark="Closest example of gated fusion. Note: preprint."),
    dict(title="IndereX-Net: an attention-guided multi-stream CNN framework with adaptive feature fusion for brain tumor classification",
         authors="S. Celik", venue="JESD, DOI 10.21923/jesd.1884698", date="2026",
         summary="Multi-stream CNN for brain-tumor MRI classification using attention and adaptive gated feature fusion.",
         remark="Supports gated fusion in this domain."),
    dict(title="Gated multimodal units for information fusion",
         authors="J. Arevalo, T. Solorio, M. Montes-y-Gomez, F. A. Gonzalez",
         venue="ICLR", date="2017",
         summary="Introduces a Gated Multimodal Unit where learned multiplicative gates control each input source's contribution.",
         remark="Foundational idea of gate-based multiplicative fusion."),
    dict(title="ATCON: attention consistency for vision models",
         authors="A. Mirzazadeh, F. Dubost, M. Pike, K. Maniar, M. Zuo, C. Lee-Messer, D. Rubin",
         venue="arXiv preprint 2210.09705 (not peer-reviewed)", date="October 2022",
         summary="Fine-tunes vision models so Grad-CAM and Guided Backprop explanation maps agree more consistently.",
         remark="Basis for a consistency objective, though not on gate activations."),
]

TECH = [
    ("Frontend", ["HTML5", "CSS3", "JavaScript"]),
    ("Backend", ["Python 3", "Flask"]),
    ("Deep learning", ["PyTorch", "torchvision"]),
    ("Image processing", ["OpenCV", "Pillow", "NumPy"]),
    ("Explainability", ["Grad-CAM"]),
    ("Training & development", ["Google Colab", "VS Code"]),
]

# Shown under the Samples gallery. EDIT THIS: name your dataset and its licence
# (e.g. "Images: <dataset name> on Kaggle, licence <CC0 / CC BY ...>").
SAMPLES_CREDIT = "Source and licence: (add your dataset name and licence here)"
