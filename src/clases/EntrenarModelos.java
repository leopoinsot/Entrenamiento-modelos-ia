package clases;

import weka.classifiers.Classifier;
import weka.classifiers.functions.Logistic;
import weka.classifiers.functions.SMO;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import clases.PreProcesadorDatos.ConjuntosDeDatos;
import java.io.File;
import weka.core.SerializationHelper;
import weka.core.converters.CSVSaver;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Standardize;

public class EntrenarModelos {

    public static void main(String[] args) {
       final String RUTA_CSV = "C:\\Users\\leonr\\Downloads\\data.csv";
        final int SEMILLA = 42;

        try {
            CargadorDatos cargador = new CargadorDatos(RUTA_CSV);
            Instances datosOriginales = cargador.cargar();
            PreProcesadorDatos preprocesador = new PreProcesadorDatos();
            Instances datosLimpios = preprocesador.preparar(datosOriginales);
            PreProcesadorDatos.ConjuntosDeDatos conjuntos = preprocesador.dividir(datosLimpios, SEMILLA);

            System.out.println("Guardando el conjunto de prueba (15%)");
            try {
                CSVSaver saver = new CSVSaver();
                saver.setInstances(conjuntos.prueba()); 
                saver.setFile(new File("test_set_15_porciento_CRUDO.csv"));
                saver.writeBatch();
                System.out.println("-> Conjunto de prueba guardado en 'test_set_15_porciento_CRUDO.csv'");
            } catch (Exception ex) {
                System.err.println("-> Error al guardar el conjunto de prueba: " + ex.getMessage());
            }
            Standardize std = new Standardize();
            std.setInputFormat(conjuntos.entrenamiento());
            Instances trainStd = Filter.useFilter(conjuntos.entrenamiento(), std);
            Instances testStd = Filter.useFilter(conjuntos.prueba(), std);
            File dir = new File("models");
            if (!dir.exists()) dir.mkdirs();
            SerializationHelper.write("models/standardize.filter", std);
            System.out.println("Filtro de estandarización guardado en: models/standardize.filter");
            Instances entrenamientoBalanceado = preprocesador.aplicarSMOTE(trainStd);
            Classifier[] modelos = { new Logistic(), new RandomForest(), new SMO() };
            String[] nombres = { "Logistic", "RandomForest", "SVM" };
            EvaluadorModelos evaluador = new EvaluadorModelos(entrenamientoBalanceado, testStd);
           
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
