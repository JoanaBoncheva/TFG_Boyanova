import numpy as np
import pennylane as qml
from pennylane import numpy as np
import os
from multiprocessing import Pool
import pickle
import argparse

## Parameters
parser = argparse.ArgumentParser(description="Run quantum processing on images.")
parser.add_argument("--data_folder", required=True, help="Input folder for data.")
parser.add_argument("--out_folder", required=True, help="Output folder for results.")
args = parser.parse_args()

data = args.data_folder
out = args.out_folder

# Crear carpetas de salida
os.makedirs(f"{out}/train", exist_ok=True)
os.makedirs(f"{out}/validation", exist_ok=True)
os.makedirs(f"{out}/test", exist_ok=True)

# Circuitos
n_qubits = 4  # Cambiado de 12 a 4 para 2x2 patches de 1 canal (gris)
graphs = {
    "closed-nn": [[0,1], [1,3], [3,2], [2,0]],  # Cuadrado cerrado
    "open-nn": [[0,1], [1,3], [3,2]]  # Línea abierta
}

dev = qml.device('default.qubit', wires=n_qubits)

## Circuito cerrado
@qml.qnode(dev, interface="autograd")
def closed_circuit(params):
    # ENCODING
    for idx in range(n_qubits):
        qml.RY(params[idx], wires=idx)
        qml.Hadamard(wires=idx)
    
    # HAMILTONIAN EVOLUTION
    for t in [0.05, 0.1]:
        for qubit in range(n_qubits):
            qml.RX(t, wires=qubit)
            qml.RZ(t/2, wires=qubit)
        for pair in graphs["closed-nn"]:
            qml.CNOT(wires=[pair[0], pair[1]])
            qml.RZ(phi=np.pi/3, wires=pair[1])
            qml.CNOT(wires=[pair[0], pair[1]])
    
    # READOUT
    for qubit in range(n_qubits):
        qml.RY(np.pi/2, wires=qubit)
    
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

## Circuito abierto

# aplicacion practica: mejor abierto (probar solo con cerrado)

@qml.qnode(dev, interface="autograd")
def open_circuit(params):
    # ENCODING
    for idx in range(n_qubits):
        qml.RY(params[idx], wires=idx)
        qml.Hadamard(wires=idx)
    
    # HAMILTONIAN EVOLUTION
    for t in [0.05, 0.1]:
        for qubit in range(n_qubits):
            qml.RX(t, wires=qubit)
            qml.RZ(t/2, wires=qubit)
        for pair in graphs["open-nn"]:
            qml.CNOT(wires=[pair[0], pair[1]])
            qml.RZ(phi=np.pi/3, wires=pair[1])
            qml.CNOT(wires=[pair[0], pair[1]])
    
    # READOUT
    for qubit in range(n_qubits):
        qml.RY(np.pi/2, wires=qubit)
    
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

## Convolución cuántica adaptada a 28x28 grayscale
array_shape = (28, 28)

def quanv(idx, image, folder):
    out_arr = np.zeros((array_shape[0]-1, array_shape[1]-1, 8))
    
    # Loop sobre patches 2x2
    for j in range(array_shape[0]-1):
        for k in range(array_shape[1]-1):
            patch = [
                image[j, k],
                image[j, k+1],
                image[j+1, k],
                image[j+1, k+1]
            ]
            patch = [p * np.pi for p in patch]
            q1_results = closed_circuit(patch)
            q2_results = open_circuit(patch)
            for c in range(4):
                out_arr[j, k, c] = q1_results[c]
                out_arr[j, k, c+4] = q2_results[c]

    # Guardar resultados usando la variable out global
    if folder == "train":
        with open(f"{out}/train/train_{idx}.pkl", "wb") as file:
            pickle.dump(out_arr, file)
    elif folder == "validation":
        with open(f"{out}/validation/val_{idx}.pkl", "wb") as file:
            pickle.dump(out_arr, file)
    elif folder == "test":
        with open(f"{out}/test/test_{idx}.pkl", "wb") as file:
            pickle.dump(out_arr, file)
    
    print(f"Processed {folder} image {idx}")


# Ejecutar preprocesado
num_cores = os.cpu_count() - 2

pool_tr = Pool(processes=num_cores)
pool_val = Pool(processes=num_cores)
pool_test = Pool(processes=num_cores)

# TRAIN
print("Quantum pre-processing of train images")
with open(f"{data}/train_imgs.pkl", "rb") as f:
    train_imgs = pickle.load(f)

for idx, img in enumerate(train_imgs):
    pool_tr.apply_async(quanv, args=(idx, img, "train"))
pool_tr.close()
pool_tr.join()

# VALIDATION
print("Quantum pre-processing of validation images")
with open(f"{data}/val_imgs.pkl", "rb") as f:
    val_imgs = pickle.load(f)

for idx, img in enumerate(val_imgs):
    pool_val.apply_async(quanv, args=(idx, img, "validation"))
pool_val.close()
pool_val.join()

# TEST
print("Quantum pre-processing of test images")
with open(f"{data}/test_imgs.pkl", "rb") as f:
    test_imgs = pickle.load(f)

for idx, img in enumerate(test_imgs):
    pool_test.apply_async(quanv, args=(idx, img, "test"))
pool_test.close()
pool_test.join()

print("Quantum preprocessing completed!")