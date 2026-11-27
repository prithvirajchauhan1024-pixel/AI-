# Qure Lab

A dependency-free, local web demo of a hybrid quantum-classical diabetes prediction pipeline.

## Run locally

Requires Python 3.9 or newer. No packages need to be installed.

```powershell
python server.py
```

On Windows installations using the Python launcher, `py server.py` also works. Open [http://127.0.0.1:4173](http://127.0.0.1:4173). The server binds to loopback only. Set `PORT` to use another local port.

Run the model checks with:

```powershell
python -m unittest
```

## Model outline

`model.py` scales seven sample features, encodes four of them into a four-qubit statevector, applies simulated `Ry` and pairwise `RZZ` gates, rotates the measurement basis, measures four Z and six ZZ observables, and combines those with the scaled inputs in a classical logistic output. `server.py` serves the website and local JSON prediction API using only Python's standard library.

This is a software demonstration: the model head uses illustrative hand-set parameters, has not been trained on or evaluated against a clinical dataset, and does not produce a calibrated medical probability. It must not be used for screening, diagnosis, or treatment decisions. Inputs are processed by the local server and are not persisted.
