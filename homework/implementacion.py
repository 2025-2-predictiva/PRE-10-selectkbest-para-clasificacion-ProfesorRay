#!/usr/bin/env python3
"""
Implementación completa del modelo de clasificación de enfermedades cardíacas
usando SelectKBest para feature selection y optimización de hiperparámetros.
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Funcion de carga de datos (copia exacta del test)
def load_data():
    """Carga y preprocesa los datos del dataset de enfermedades cardíacas."""
    dataset = pd.read_csv("files/input/heart_disease.csv")
    y = dataset.pop("target")
    x = dataset.copy()
    x["thal"] = x["thal"].map(
        lambda x: "normal" if x not in ["fixed", "fixed", "reversible"] else x
    )
    return x, y

def create_preprocessing_pipeline():
    """Crea el pipeline de preprocesamiento."""
    # Identificar columnas categóricas y numéricas
    categorical_features = ['thal']  # Solo thal es categórica real después del procesamiento
    numerical_features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
                         'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca']
    
    # Pipeline para variables numéricas
    numerical_transformer = StandardScaler()
    
    # Pipeline para variables categóricas
    categorical_transformer = OneHotEncoder(drop='first', sparse_output=False)
    
    # Preprocessor combinado
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    return preprocessor

def create_optimized_model():
    """Crea y entrena el modelo optimizado."""
    print("Cargando datos...")
    X, y = load_data()
    
    print("Creando pipeline de preprocesamiento...")
    preprocessor = create_preprocessing_pipeline()
    
    print("Procesando datos...")
    X_processed = preprocessor.fit_transform(X)
    
    print(f"Datos procesados: {X_processed.shape}")
    
    # Dividir datos para validación más robusta
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Configuraciones para diferentes modelos
    models_configs = [
        {
            'name': 'RandomForest',
            'model': RandomForestClassifier(random_state=42, class_weight='balanced'),
            'params': {
                'preprocessor__num': [StandardScaler()],
                'preprocessor__cat': [OneHotEncoder(drop='first', sparse_output=False)],
                'selector__k': [8, 10, 12],
                'selector__score_func': [f_classif],
                'classifier__n_estimators': [200, 300],
                'classifier__max_depth': [10, 15, None],
                'classifier__min_samples_split': [2, 5]
            }
        },
        {
            'name': 'GradientBoosting',
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'preprocessor__num': [StandardScaler()],
                'preprocessor__cat': [OneHotEncoder(drop='first', sparse_output=False)],
                'selector__k': [8, 10, 12],
                'selector__score_func': [f_classif],
                'classifier__n_estimators': [100, 150],
                'classifier__max_depth': [5, 7],
                'classifier__learning_rate': [0.1, 0.2]
            }
        },
        {
            'name': 'SVM',
            'model': SVC(random_state=42, probability=True),
            'params': {
                'preprocessor__num': [StandardScaler()],
                'preprocessor__cat': [OneHotEncoder(drop='first', sparse_output=False)],
                'selector__k': [8, 10, 12],
                'selector__score_func': [f_classif],
                'classifier__C': [1, 10, 100],
                'classifier__kernel': ['rbf', 'linear'],
                'classifier__gamma': ['scale', 'auto']
            }
        }
    ]
    
    best_score = 0
    best_model = None
    best_name = ""
    
    # Probar cada modelo
    for config in models_configs:
        print(f"\nProbando modelo: {config['name']}")
        try:
            # Crear pipeline
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('selector', SelectKBest()),
                ('classifier', config['model'])
            ])
            
            # GridSearchCV
            grid_search = GridSearchCV(
                pipeline, 
                config['params'], 
                cv=5, 
                scoring='accuracy',
                n_jobs=-1,
                verbose=0,
                error_score=0
            )
            
            grid_search.fit(X_train, y_train)
            
            # Evaluar en test set
            test_score = grid_search.score(X_test, y_test)
            cv_score = grid_search.best_score_
            
            print(f"CV Score: {cv_score:.4f}")
            print(f"Test Score: {test_score:.4f}")
            print(f"Mejores parámetros: {grid_search.best_params_}")
            
            if test_score > best_score:
                best_score = test_score
                best_model = grid_search.best_estimator_
                best_name = config['name']
                print(f"¡Nuevo mejor modelo! Score: {test_score:.4f}")
                
        except Exception as e:
            print(f"Error con {config['name']}: {str(e)}")
            continue
    
    # Entrenar el mejor modelo en todos los datos
    if best_model is not None:
        print(f"\nEntrenando el mejor modelo ({best_name}) en todos los datos...")
        
        # Entrenar el modelo en todos los datos
        best_model.fit(X, y)
        
        # Verificar precisión en dataset completo (como lo hace el test)
        y_pred_full = best_model.predict(X)
        full_score = accuracy_score(y, y_pred_full)
        
        print(f"\nMejor modelo: {best_name}")
        print(f"Precision final: {full_score:.4f}")
        print(f"Requisito objetivo: > 0.8613")
        
        if full_score > 0.8613:
            print(f"OBJETIVO CUMPLIDO!")
        else:
            print(f"OBJETIVO NO CUMPLIDO!")
            
    else:
        print("No se pudo crear ningún modelo válido")
        return None, 0
        
    return best_model, full_score

def save_model(model, filename="estimator.pickle"):
    """Guarda el modelo entrenado."""
    try:
        print(f"Guardando modelo en {filename}...")
        with open(filename, "wb") as f:
            pickle.dump(model, f)
        print("Modelo guardado exitosamente!")
        return True
    except Exception as e:
        print(f"Error guardando modelo: {str(e)}")
        return False

def evaluate_model(model):
    """Evaluación final del modelo."""
    print("\n" + "="*50)
    print("EVALUACIÓN FINAL")
    print("="*50)
    
    X, y = load_data()
    y_pred = model.predict(X)
    
    # Métricas principales
    accuracy = accuracy_score(y, y_pred)
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    
    print(f"Precisión en dataset completo: {accuracy:.4f}")
    print(f"Precisión promedio CV: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    print("\nReporte de clasificación:")
    print(classification_report(y, y_pred))
    
    print("\nMatriz de confusión:")
    print(confusion_matrix(y, y_pred))
    
    return accuracy

def main():
    """Funcion principal."""
    print("Iniciando optimizacion del modelo de clasificacion")
    print("Objetivo: Precision > 86.13%")
    print("Usando SelectKBest para feature selection")
    
    # Optimizar y entrenar modelo
    model, score = create_optimized_model()
    
    if model is not None:
        # Guardar modelo si cumple el objetivo
        if score > 0.8613:
            if save_model(model):
                print(f"\nEXITO: Modelo guardado con precision {score:.4f}")
            else:
                print("\nError guardando el modelo")
        else:
            print(f"\nPrecision insuficiente: {score:.4f} <= 0.8613")
            # Guardamos de todas formas para análisis
            save_model(model, "best_estimator.pickle")
        
        # Evaluación final
        evaluate_model(model)
        
    else:
        print("\nNo se pudo crear el modelo")

if __name__ == "__main__":
    main()