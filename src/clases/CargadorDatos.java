package clases;

import weka.core.Instances;
import weka.core.converters.CSVLoader;
import java.io.File;
import java.io.IOException;

public class CargadorDatos {

    private final String rutaArchivo;

    public CargadorDatos(String ruta) {
        this.rutaArchivo = ruta;
    }

    public Instances cargar() throws IOException {
        CSVLoader loader = new CSVLoader();
        loader.setSource(new File(rutaArchivo));
        Instances data = loader.getDataSet();
        System.out.println("Instancias cargadas: " + data.numInstances());
        System.out.println("Atributos iniciales: " + data.numAttributes());
        return data;
    }
}
