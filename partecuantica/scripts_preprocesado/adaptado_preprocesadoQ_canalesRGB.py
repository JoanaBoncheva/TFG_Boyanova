import numpy as np
import os
from multiprocessing import Pool
import pickle
import argparse

# parametros
parser = argparse.ArgumentParser(description="Run quantum processing on RGB images with stride=2.")
parser.add_argument("--data_folder", required=True, help="Folder with train_imgs.pkl, val_imgs.pkl, test_imgs.pkl")
parser.add_argument("--out_folder", required=True, help="Output folder to save quantum pkl images")
args = parser.parse_args()

data = args.data_folder
out = args.out_folder

# dirs de salida
os.makedirs(f"{out}/train", exist_ok=True)
os.makedirs(f"{out}/validation", exist_ok=True)
os.makedirs(f"{out}/test", exist_ok=True)


array_h, array_w, array_c = 28, 28, 3   # RGB 28×28
n_qubits = 12                           # 2×2×3 = 12 values → 12 qubits

# qnodes dentro de la funcion de cuanvolucion
def quanv(idx, image, folder):
    import pennylane as qml
    from pennylane import numpy as pnp

    dev = qml.device("default.qubit", wires=n_qubits)

    graphs = {
        "closed-nn": [[i, (i+1) % n_qubits] for i in range(n_qubits)],
        "open-nn":   [[i, i+1] for i in range(n_qubits-1)]
    }

    @qml.qnode(dev)
    def closed_circuit(params):
        for i in range(n_qubits):
            qml.RY(params[i], wires=i)
            qml.Hadamard(wires=i)

        for t in [0.05, 0.1]:
            for q in range(n_qubits):
                qml.RX(t, wires=q)
                qml.RZ(t/2, wires=q)
            for a,b in graphs["closed-nn"]:
                qml.CNOT(wires=[a,b])
                qml.RZ(pnp.pi/3, wires=b)
                qml.CNOT(wires=[a,b])

        for q in range(n_qubits):
            qml.RY(pnp.pi/2, wires=q)

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    @qml.qnode(dev)
    def open_circuit(params):
        for i in range(n_qubits):
            qml.RY(params[i], wires=i)
            qml.Hadamard(wires=i)

        for t in [0.05, 0.1]:
            for q in range(n_qubits):
                qml.RX(t, wires=q)
                qml.RZ(t/2, wires=q)
            for a,b in graphs["open-nn"]:
                qml.CNOT(wires=[a,b])
                qml.RZ(pnp.pi/3, wires=b)
                qml.CNOT(wires=[a,b])

        for q in range(n_qubits):
            qml.RY(pnp.pi/2, wires=q)

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


    # Q convolucion con stride 2
    H_out = ((array_h - 2) // 2) + 1   
    W_out = ((array_w - 2) // 2) + 1   
    out_arr = np.zeros((H_out, W_out, 24), dtype=np.float32)

    for j in range(0, array_h - 1, 2):
        for k in range(0, array_w - 1, 2):
            patch_vals = []
            for ch in range(array_c):
                patch_vals.extend([
                    image[j,   k,   ch],
                    image[j,   k+1, ch],
                    image[j+1, k,   ch],
                    image[j+1, k+1, ch]
                ])

            params = pnp.array(patch_vals) * pnp.pi

            q1 = closed_circuit(params)
            q2 = open_circuit(params)

            h = j // 2
            w = k // 2

            for q in range(n_qubits):
                out_arr[h, w, q]           = float(q1[q])
                out_arr[h, w, q+n_qubits] = float(q2[q])

    # guardamos resultado
    if folder == "train":
        path = f"{out}/train/train_{idx}.pkl"
    elif folder == "validation":
        path = f"{out}/validation/val_{idx}.pkl"
    else:
        path = f"{out}/test/test_{idx}.pkl"

    with open(path, "wb") as f:
        pickle.dump(out_arr, f)


# multiprocesado
num_cores = max(1, os.cpu_count() - 2)
print(f"Using {num_cores} processes")

def process_split(split, filename):
    print(f"Quantum pre-processing of {split} images")

    with open(filename, "rb") as f:
        imgs = pickle.load(f)

    pool = Pool(processes=num_cores)

    results = []
    for idx, img in enumerate(imgs):
        img_np = np.asarray(img, dtype=np.float32)
        r = pool.apply_async(quanv, args=(idx, img_np, split))
        results.append(r)

    # errores
    for r in results:
        r.get()

    pool.close()
    pool.join()


process_split("train",      f"{data}/train_imgs.pkl")
process_split("validation", f"{data}/val_imgs.pkl")
process_split("test",       f"{data}/test_imgs.pkl")

print("Quantum preprocessing completed!")

