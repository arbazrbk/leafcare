"""
Business logic of the detection app, kept out of the views:

    images.py       LeafImage          an uploaded photo, ready for the models
    stage_model.py  StageModel         one trained Keras CNN
    demo.py         DemoPredictor      fake answers while a model is not trained yet
    pipeline.py     DetectionPipeline  the 3 CNN steps, one class per step
    gradcam.py      GradCam            heatmap of where the model looked; HeatmapRenderer draws it
    advisor.py      OllamaAdvisor      short explanation and cure from an open-source LLM
"""
