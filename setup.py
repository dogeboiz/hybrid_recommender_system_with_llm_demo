from setuptools import find_packages, setup

setup(
    name="hybrid-recommender-llm",
    version="0.2.0",
    description="Hybrid MF/LightGCN + semantic bridge + RAG recommender",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "sentence-transformers>=2.2.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "faiss-cpu>=1.7.4",
        "tqdm>=4.65.0",
    ],
)
