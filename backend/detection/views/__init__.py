"""
Views of the detection app, one file per part of the website:

    pages.py     Home, How it works, Detect
    diseases.py  disease library and one page per disease
    history.py   the user's saved scans, one result page per scan, report a wrong result
    api.py       JSON for the detect page: predict, AI advice, status
"""
from .api import AdviceView, PredictView, StatusView
from .diseases import DiseaseDetailView, DiseaseListView
from .history import ClearHistoryView, HistoryView, ScanDetailView
from .pages import DetectView, HomeView, HowItWorksView

__all__ = [
    "HomeView", "HowItWorksView", "DetectView",
    "DiseaseListView", "DiseaseDetailView",
    "HistoryView", "ScanDetailView", "ClearHistoryView",
    "PredictView", "AdviceView", "StatusView",
]
