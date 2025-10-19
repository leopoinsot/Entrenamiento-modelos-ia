package clases;

import weka.core.Attribute;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.supervised.instance.SMOTE;
import weka.filters.unsupervised.attribute.Remove;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;
import weka.filters.unsupervised.attribute.Standardize;
import java.util.Random;

public class PreProcesadorDatos {

    public record ConjuntosDeDatos(Instances entrenamiento, Instances validacion, Instances prueba) {}

    public Instances preparar(Instances datos) throws Exception {
        // Eliminar la columna 'id'
        Attribute idAtt = datos.attribute("id");
        if (idAtt != null) {
            Remove remove = new Remove();
            remove.setAttributeIndices(String.valueOf(idAtt.index() + 1));
            remove.setInputFormat(datos);
            datos = Filter.useFilter(datos, remove);
            System.out.println("Atributo 'id' eliminado. Atributos restantes: " + datos.numAttributes());
        }

        // Definir el atributo clase
        Attribute classAtt = datos.attribute("diagnosis");
        if (classAtt != null) {
            datos.setClassIndex(classAtt.index());
        } else {
            datos.setClassIndex(datos.numAttributes() - 1);
        }
        System.out.println("El atributo clase es: " + datos.classAttribute().name());

        // Preprocesamiento
        ReplaceMissingValues rmv = new ReplaceMissingValues();
        rmv.setInputFormat(datos);
        datos = Filter.useFilter(datos, rmv);

        Standardize std = new Standardize();
        std.setInputFormat(datos);
        datos = Filter.useFilter(datos, std);

        System.out.println("Datos preprocesados (valores faltantes reemplazados y estandarizacion aplicada).");
        return datos;
    }

    public ConjuntosDeDatos dividir(Instances datos, int semilla) {
        datos.randomize(new Random(semilla));
        if (datos.classAttribute().isNominal()) {
            datos.stratify(10);
        }
        int n = datos.numInstances();
        int trainSize = (int) Math.round(n * 0.70);
        int valSize = (int) Math.round(n * 0.15);
        int testSize = n - trainSize - valSize;

        Instances entrenamiento = new Instances(datos, 0, trainSize);
        Instances validacion = new Instances(datos, trainSize, valSize);
        Instances prueba = new Instances(datos, trainSize + valSize, testSize);

        System.out.println("Division de datos -> entrenamiento: " + entrenamiento.numInstances() +
                           ", validacion: " + validacion.numInstances() +
                           ", prueba: " + prueba.numInstances());
        return new ConjuntosDeDatos(entrenamiento, validacion, prueba);
    }

    public Instances aplicarSMOTE(Instances datosEntrenamiento) throws Exception {
        SMOTE smote = new SMOTE();
        smote.setPercentage(100.0);
        smote.setInputFormat(datosEntrenamiento);
        Instances entrenamientoBalanceado = Filter.useFilter(datosEntrenamiento, smote);
        System.out.println("Instancias de entrenamiento despues de SMOTE: " + entrenamientoBalanceado.numInstances());
        return entrenamientoBalanceado;
    }
}
