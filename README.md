# Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

## Live Demo
**[Launch Shopper Spectrum App](https://shopper-spectrum-blus8jt5rjeknqfbwprmc9.streamlit.app/)**

## Project Structure
- `Shopper_Spectrum_Analysis.ipynb`: Full Jupyter Notebook covering Data Cleaning, EDA, RFM Engineering, K-Means Clustering (Elbow & Silhouette evaluation), and Item-Based Collaborative Filtering.
- `train_pipeline.py`: Automated script that cleans `online_retail.csv`, trains the K-Means & Cosine Similarity models, and exports serialized artifacts into `artifacts/`.
- `app.py`: Interactive Streamlit web application featuring Executive EDA, Product Recommender, and Customer Segmentation modules.
- `requirements.txt`: Python dependencies.

## Quickstart
```bash
pip install -r requirements.txt
python train_pipeline.py
streamlit run app.py
```
