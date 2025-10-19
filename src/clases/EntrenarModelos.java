package clases;

import weka.classifiers.Classifier;
import weka.classifiers.functions.Logistic;
import weka.classifiers.functions.SMO;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import clases.PreProcesadorDatos.ConjuntosDeDatos;
import java.io.File;
import weka.core.SerializationHelper;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Standardize;

public class EntrenarModelos {

    public static void main(String[] args) {
       final String RUTA_CSV = "C:\\Users\\leonr\\Downloads\\data.csv";
        final int SEMILLA = 42;

        try {
            // 1️⃣ Cargar los datos
            CargadorDatos cargador = new CargadorDatos(RUTA_CSV);
            Instances datosOriginales = cargador.cargar();

            // 2️⃣ Preprocesar los datos
            PreProcesadorDatos preprocesador = new PreProcesadorDatos();
            Instances datosLimpios = preprocesador.preparar(datosOriginales);

            // 3️⃣ Crear y aplicar el filtro de estandarización global
            Standardize std = new Standardize();
            std.setInputFormat(datosLimpios);
            Instances datosEstandarizados = Filter.useFilter(datosLimpios, std);

            // Guardar el filtro para usarlo en predicciones
            File dir = new File("models");
            if (!dir.exists()) dir.mkdirs();
            SerializationHelper.write("models/standardize.filter", std);
            System.out.println("Filtro de estandarización guardado en: models/standardize.filter");

            // 4️⃣ Dividir y aplicar SMOTE
            PreProcesadorDatos.ConjuntosDeDatos conjuntos = preprocesador.dividir(datosEstandarizados, SEMILLA);
            Instances entrenamientoBalanceado = preprocesador.aplicarSMOTE(conjuntos.entrenamiento());

            // 5️⃣ Entrenar y evaluar modelos
            Classifier[] modelos = { new Logistic(), new RandomForest(), new SMO() };
            String[] nombres = { "Logistic", "RandomForest", "SVM" };

            EvaluadorModelos evaluador = new EvaluadorModelos(entrenamientoBalanceado, conjuntos.prueba());
            for (int i = 0; i < modelos.length; i++) {
                evaluador.evaluar(modelos[i], nombres[i], SEMILLA);
            }

            System.out.println("\n=========== PROCESO FINALIZADO ===========");

        } catch (Exception e) {
            System.err.println("❌ Ocurrió un error durante la ejecución: " + e.getMessage());
            e.printStackTrace();
        }
    }
}
