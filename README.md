# 🔬 DL_Engineering_TP4 : Vision Avancée, Segmentation (U-Net) et 3D

## 🌟 Aperçu du Projet

Ce dépôt contient l'implémentation du Travail Pratique 4 (*TP 4*), axé sur les architectures avancées de Vision par Ordinateur :
1.  **Segmentation Sémantique** : Implémentation de l'architecture **U-Net** et de ses métriques spécifiques (Dice, IoU).
2.  **Analyse Volumétrique** : Implémentation et suivi d'un bloc **Conv3D** pour les données 3D.
3.  **MLOps** : Application du suivi d'expérimentation via **MLflow** pour toutes les architectures.

\small \textit{Note : En l'absence des données médicales spécifiques (Kaggle DSB 2018), l'entraînement U-Net a été simulé, mais l'architecture, les métriques et le tracking MLflow sont complets et fonctionnels.} \normalsize


## 🛠️ Prise en Main 


### 2. Configuration et Lancement

1.  **Configuration :** Installez les dépendances :
    ```bash
    pip install -r requirements.txt
    ```

2.  **Exécution :** Exécutez le script pour construire les modèles et enregistrer les runs dans MLflow :
    ```bash
    python unet_segmentation.py
    ```

3.  **Visualisation :** Lancez l'interface MLflow pour inspecter les deux expériences et les artefacts (configurations JSON des modèles) :
    ```bash
    python -m mlflow ui
    ```
    Accédez à l'interface sur **`http://127.0.0.1:5000`**.

---
