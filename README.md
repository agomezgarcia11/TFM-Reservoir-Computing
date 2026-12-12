# Predicción de ventanas de transmisión satélite-IoT mediante Reservoir Computing

Trabajo Fin de Máster - Ingeniería de Telecomunicación
Universitat Oberta de Catalunya (UOC)

Autora: Andrea Gómez García

Repositorio del proyecto: https://github.com/agomezgarcia11/TFM-Reservoir-Computing

## Descripción

Este proyecto estudia la predicción de oportunidades de
transmisión entre sensores NB-IoT sin GNSS y satélites
de órbita terrestre baja (LEO).

Se comparan tres modelos de aprendizaje automático:

- Random Forest (RF)
- Long Short-Term Memory (LSTM)
- Echo State Network (ESN), basada en Reservoir Computing

El objetivo es evaluar la capacidad de estos modelos para
identificar oportunidades de transmisión y analizar sus
limitaciones en dispositivos con recursos restringidos.

## Escenarios experimentales

Se consideran dos escenarios:

- Escenario A: características completas, incluyendo
  información geométrica y del enlace calculada mediante
  simulación orbital.

- Escenario B: características restringidas a información
  que podría estar disponible en un sensor sin GNSS.

La comparación permite analizar cómo afecta la
disponibilidad de información al rendimiento predictivo.

## Entorno

La evaluación se ha ejecutado utilizando:

- Python 3.11.9
- NumPy 2.4.6
- pandas 3.1.2
- SciPy 1.17.1
- scikit-learn 1.9.1
- PyTorch 2.15.0
- joblib 1.6.0
- Skyfield 1.55
- sgp4 2.27

Las dependencias se encuentran en requirements.txt.

## Instalación

Clonar el repositorio y acceder a su directorio.

Crear un entorno virtual:

    python -m venv .venv

Activarlo en PowerShell:

    .\.venv\Scripts\Activate.ps1

Instalar las dependencias:

    python -m pip install -r requirements.txt

## Evaluación de los modelos

Desde la raíz del proyecto, ejecutar:

    python src/evaluar_modelos_h30_test.py

El script evalúa los modelos RF, LSTM y ESN
en los escenarios A y B.

Utiliza los modelos previamente entrenados,
las secuencias de TEST y los umbrales
seleccionados durante VALIDATION.

Los resultados se almacenan en:

    results/ml/evaluacion_h30_test/

El archivo principal es:

    comparativa_test.csv

## Resultados

Los resultados de TEST muestran diferencias
importantes entre los escenarios.

Escenario A:

- RF: F1 = 0.9916
- LSTM: F1 = 0.8989
- ESN: F1 = 0.8385

Escenario B:

- RF: F1 = 0.0246
- LSTM: F1 = 0.0245
- ESN: F1 = 0.0246

En el escenario A se obtiene un rendimiento elevado
al disponer de información geométrica y del enlace.

En el escenario B, los modelos presentan numerosos
falsos positivos y una precisión muy reducida.

Estos resultados evidencian las dificultades de
predecir oportunidades de transmisión utilizando
únicamente información restringida.

## Limitaciones

Las etiquetas de transmisión proceden de una
simulación orbital y de un modelo simplificado
del enlace radioeléctrico.

Los resultados no constituyen una validación
experimental sobre un sensor NB-IoT real.

La reproducción de TEST utiliza modelos ya
entrenados y no requiere repetir el entrenamiento.

La instalación y ejecución desde un entorno
completamente limpio están pendientes de validar.

## Trabajo previo

Este proyecto toma como referencia el trabajo de
Pablo García Carneros:

Predicción de Ventanas de Visibilidad de Satélites
en Entornos Remotos utilizando Machine Learning
para Sensores IoT.

Repositorio original:
https://github.com/pgarccar/TFM

El presente TFM amplía la comparación incorporando
Echo State Networks y diferenciando escenarios
según la información disponible para el predictor.

## Licencias

La memoria académica de este Trabajo Fin de Máster está sujeta a la licencia Creative Commons Reconocimiento-NoComercial-SinObraDerivada 3.0 España (CC BY-NC-ND 3.0 ES).

La licencia aplicable al código fuente, los modelos entrenados y los conjuntos de datos se encuentra pendiente de revisión.

Los materiales procedentes de trabajos anteriores conservan sus respectivos derechos y condiciones de utilización.






## Licencias y condiciones de uso

Este repositorio forma parte del Trabajo Fin de Máster de
Andrea Gómez García en la Universitat Oberta de Catalunya (UOC).

Las condiciones de uso se diferencian según el tipo de material.

### Memoria y documentación

La memoria académica y la documentación original de la autora
están sujetas a la licencia Creative Commons
Reconocimiento-NoComercial-SinObraDerivada 3.0 España
(CC BY-NC-ND 3.0 ES).

Licencia: https://creativecommons.org/licenses/by-nc-nd/3.0/es/

Esta licencia permite compartir los documentos originales
con reconocimiento de autoría, sin fines comerciales y
sin distribuir versiones modificadas.

### Código fuente

Se propone utilizar la licencia MIT para el código Python
desarrollado originalmente por la autora.

Su aplicación definitiva queda pendiente de verificar
la autoría y los derechos de distribución de cada archivo.

El código reutilizado o adaptado de terceros no queda
incluido automáticamente en esta propuesta.

### Conjuntos de datos

Se propone Creative Commons Reconocimiento 4.0 Internacional
(CC BY 4.0) para los conjuntos de datos originales sobre
los que la autora disponga de los derechos necesarios.

Licencia propuesta: https://creativecommons.org/licenses/by/4.0/

La aplicación de esta licencia queda pendiente de revisar
la procedencia de los datos y sus condiciones de redistribución.

Los datos orbitales obtenidos de fuentes externas,
incluidos los TLE de CelesTrak, mantienen las condiciones
aplicables de sus respectivas fuentes.

### Modelos entrenados

Los modelos Random Forest, LSTM y Echo State Network
se proporcionan como resultados experimentales.

Sus condiciones específicas de reutilización y
redistribución están pendientes de revisión.

### Reconocimiento del trabajo previo

Este proyecto toma como referencia el Trabajo Fin de Máster
de Pablo García Carneros:

"Predicción de Ventanas de Visibilidad de Satélites en
Entornos Remotos utilizando Machine Learning para Sensores IoT".

Repositorio original: https://github.com/pgarccar/TFM

El presente trabajo amplía el enfoque mediante la incorporación
de Echo State Networks y la comparación de escenarios con
diferentes conjuntos de características.

La referencia al trabajo anterior no implica que su código
o sus datos estén sujetos a las licencias propuestas para
los materiales originales de este repositorio.

### Estado de las licencias

Las licencias MIT y CC BY 4.0 son propuestas pendientes
de aplicación definitiva hasta completar la revisión
de autoría, procedencia y permisos de redistribución.

Ninguna licencia declarada en este repositorio sustituye
ni modifica los derechos de terceros.

Para información adicional sobre autoría y materiales
reutilizados, consultar [NOTICE.md](NOTICE.md).

