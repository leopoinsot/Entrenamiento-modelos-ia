package clases;

import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.core.Instances;
import weka.core.SerializationHelper;
import java.io.File;
import java.util.Random;

public class EvaluadorModelos {

    private final Instances datosEntrenamiento;
    private final Instances datosPrueba;

    public EvaluadorModelos(Instances datosEntrenamiento, Instances datosPrueba) {
        this.datosEntrenamiento = datosEntrenamiento;
        this.datosPrueba = datosPrueba;
    }

    public void evaluar(Classifier modelo, String nombreModelo, int semilla) throws Exception {
        System.out.println("\n==================== Modelo: " + nombreModelo + " ====================");

        // Validacion cruzada (k=10)
        System.out.println("--- Evaluacion con Validacion Cruzada (en datos de entrenamiento) ---");
        Evaluation evalCV = new Evaluation(datosEntrenamiento);
        evalCV.crossValidateModel(modelo, datosEntrenamiento, 10, new Random(semilla));
        imprimirMetricas("CV", evalCV);

        // Entrenamiento y prueba
        modelo.buildClassifier(datosEntrenamiento);
        System.out.println("\n--- Evaluacion en el Conjunto de Prueba ---");
        Evaluation evalTest = new Evaluation(datosEntrenamiento);
        evalTest.evaluateModel(modelo, datosPrueba);
        imprimirMetricas("Test", evalTest);
        imprimirMatrizConfusion(evalTest);
        imprimirAUC(evalTest);

        guardarModelo(modelo, nombreModelo);
    }

    private void imprimirMetricas(String prefijo, Evaluation eval) {
        if (prefijo.equals("CV")) {
            System.out.printf("CV Accuracy (promedio): %.2f%%\n", eval.pctCorrect());
        } else {
            System.out.printf("%s Accuracy:            %.2f%%\n", prefijo, eval.pctCorrect());
        }
        System.out.printf("%s Precision Ponderada: %.4f\n", prefijo, eval.weightedPrecision());
        System.out.printf("%s Recall Ponderado:    %.4f\n", prefijo, eval.weightedRecall());
        System.out.printf("%s F1-Score Ponderado:  %.4f\n", prefijo, eval.weightedFMeasure());
    }

    private void imprimirMatrizConfusion(Evaluation eval) throws Exception {
        double[][] cm = eval.confusionMatrix();
        String clase0 = datosPrueba.classAttribute().value(0);
        String clase1 = datosPrueba.classAttribute().value(1);

        System.out.println("Matriz de confusion (Prueba):");
        System.out.println(" Pred. " + clase0 + "  Pred. " + clase1);
        System.out.println("---------------------------------");
        for (int r = 0; r < cm.length; r++) {
            System.out.print("Real " + datosPrueba.classAttribute().value(r) + " | ");
            for (int c = 0; c < cm[r].length; c++) {
                System.out.print((int) cm[r][c] + "        ");
            }
            System.out.println();
        }
    }

    private void imprimirAUC(Evaluation eval) {
        int posIndex = datosPrueba.classAttribute().indexOfValue("M");
        if (posIndex == -1) posIndex = datosPrueba.classAttribute().indexOfValue("malignant");
        if (posIndex == -1) posIndex = 1; // fallback

        try {
            double auc = eval.areaUnderROC(posIndex);
            System.out.printf("AUC (para clase '%s'):   %.4f\n",
                    datosPrueba.classAttribute().value(posIndex), auc);
        } catch (Exception e) {
            System.out.println("AUC no se pudo calcular para este modelo/datos.");
        }
    }

    private void guardarModelo(Classifier modelo, String nombreModelo) throws Exception {
        File dir = new File("models");
        if (!dir.exists()) {
            dir.mkdirs();
        }
        String rutaArchivo = "models/" + nombreModelo + ".model";
        SerializationHelper.write(rutaArchivo, modelo);
        System.out.println("\nModelo guardado en: " + rutaArchivo);
    }
}
