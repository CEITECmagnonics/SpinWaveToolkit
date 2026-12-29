# SpinWaveToolkit

[![PyPI version](https://img.shields.io/pypi/v/SpinWaveToolkit)](https://pypi.org/project/SpinWaveToolkit/)
[![Python versions](https://img.shields.io/pypi/pyversions/SpinWaveToolkit)](https://pypi.org/project/SpinWaveToolkit/)
[![Downloads](https://img.shields.io/pypi/dm/SpinWaveToolkit)](https://pypistats.org/packages/spinwavetoolkit)
[![License](https://img.shields.io/github/license/CEITECmagnonics/SpinWaveToolkit)](https://github.com/CEITECmagnonics/SpinWaveToolkit/blob/master/LICENSE)
[![Tests](https://github.com/CEITECmagnonics/SpinWaveToolkit/actions/workflows/test.yml/badge.svg?branch=master)](https://github.com/CEITECmagnonics/SpinWaveToolkit/actions/workflows/test.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/CEITECmagnonics/SpinWaveToolkit/python-coverage-comment-action-data/endpoint.json)](https://github.com/CEITECmagnonics/SpinWaveToolkit/tree/python-coverage-comment-action-data)
[![Docs](https://github.com/CEITECmagnonics/SpinWaveToolkit/actions/workflows/build_deploy_docs.yml/badge.svg)](https://ceitecmagnonics.github.io/SpinWaveToolkit/stable/index.html)
[![Paper](https://img.shields.io/badge/DOI-10.1088%2F1361--648X%2Fae6430-blue)](https://doi.org/10.1088/1361-648X/ae6430)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

<img src="https://raw.githubusercontent.com/CEITECmagnonics/SpinWaveToolkit/master/docs/source/_static/logo+text.svg#L1" width=60%>

SpinWaveToolkit is an open-source Python package which provides analytical tools for spin-wave physics and research.

> [!TIP]
> This package could use some updating. If you want to contrubute, see [CONTRIBUTING GUIDELINES](CONTRIBUTING.md).


## Installation

Currently you can either
1. *(recommended)* install latest release from PyPI via `pip` by typing in the command line
```
py -m pip install SpinWaveToolkit --user
```
2. or install from GitHub any branch via `pip` by typing in the command line
```
py -m pip install https://github.com/CEITECmagnonics/SpinWaveToolkit/tarball/<branch-name> --user
```
<details>
<summary> older installation approaches <i>(not recommended)</i> </summary>

3. or copy the [SpinWaveToolkit][SWTpy] folder to your `site-packages` folder manually. Usually (on Windows machines) located at
```
C:\Users\<user>\AppData\Roaming\Python\Python<python-version>\site-packages
```
for user-installed modules, or at
```
C:\<python-installation-folder>\Python<python-version>\Lib\site-packages
```
for global modules.
</details>


## Dependencies
The SpinWaveToolkit package is compatible with Python >=3.10, and uses the following modules:
- [numpy] >1.20 (>2.0 is also ok, bugs be reported in [Issues])
- [scipy] >1.8
- [tqdm] >4.66

> [!NOTE]
> If you encounter compatibility errors in contradiction with this list, let us know by posting your findings in a new [Issue][Issues].

## About
This package provides analytical tools in spin-wave physics. This section gives an overview of its capabilites. All functionalities are described in the [SpinWaveToolkit Documentation][docs].

Features:
- Calculation of the dispersion relation and derived quantities for several systems using analytical, semi-analytical, and numerical models. These include
  - single magnetic layer (thin film) surrounded by dielectrics [^1] [^2],
  - coupled magnetic double layer (e.g. a synthetic antiferromagnet) [^3],
  - single magnetic layer inductively coupled to a superconducting layer from one side [^4].
- Simple magnetic material management using a `Material` class.
- Functions for modelling Brillouin light scattering (BLS) signal and experiments.


### Example
Example of calculation of the spin-wave dispersion relation `f(k_xi)`, and other important quantities, for the lowest-order mode in a 30 nm thick NiFe (Permalloy) layer.
```Python
import numpy as np
import SpinWaveToolkit as SWT

kxi = np.linspace(1e-6, 150e6, 150)

PyChar = SWT.SingleLayer(Bext=20e-3, kxi=kxi, theta=np.pi/2,
                         phi=np.pi/2, d=30e-9, weff=2e-6,
                         boundary_cond=1, material=SWT.NiFe)
DispPy = PyChar.GetDispersion()*1e-9/(2*np.pi)  # GHz
vgPy = PyChar.GetGroupVelocity()*1e-3  # km/s
lifetimePy = PyChar.GetLifetime()*1e9  # ns
decLen = PyChar.GetDecLen()*1e6  # um
```
For more examples (with images) look [here](https://ceitecmagnonics.github.io/SpinWaveToolkit/stable/examples.html).

### Try it yourself
Explore the capabilities with our new web-based calculator: [SWTweb] at [https://ceitecmagnonics.github.io/SWTweb/][SWTweb]. Rapid calculations, parameter sweeps, BLS signal modelling — all runs locally in your browser, powered by SpinWaveToolkit.

## Cite us

If you use SpinWaveToolkit in your work, please cite it as follows:

[1] Klíma, J. *et al.* "SpinWaveToolkit: Python package for (semi-)analytical calculations in the field of spin-wave physics" [Journal of Physics: Condensed Matter 38, 175802 (2026)](https://doi.org/10.1088/1361-648X/ae6430)
[2] Klíma, J., Krčma, J., & Wojewoda, O.  "SpinWaveToolkit: Set of tools useful in spin wave research." GitHub, 2026. [https://github.com/CEITECmagnonics/SpinWaveToolkit]()


BibTeX entry:
``` BibTeX
@article{klima2026,
    title = {{SpinWaveToolkit}: python package for (semi-)analytical calculations in the field of spin-wave physics},
    author = {Klíma,  Jan and Wojewoda,  Ondřej and Krčma,  Jakub and Hrtoň,  Martin and Pavelka,  Dominik and Holobrádek,  Jakub and Urbánek,  Michal},
    journal = {Journal of Physics: Condensed Matter},
    volume = {38},
    number = {17},
    pages = {175802},
    year = {2026},
    url = {http://dx.doi.org/10.1088/1361-648X/ae6430},
    doi = {10.1088/1361-648x/ae6430},
}

@online{swt,
    author = {Klíma, Jan and Krčma, Jakub and Wojewoda, Ondřej},
    title = {SpinWaveToolkit: Set of tools useful in spin wave research},
    year = {2026},
    publisher = {GitHub},
    version = {1.3.0},
    url = {https://github.com/CEITECmagnonics/SpinWaveToolkit},
    language = {en},
}
```

All sources of models used within the SpinWaveToolkit are cited in their respective documentation. Consider citing them as well if you use these models.



[^1]: B. A. Kalinikos and A. N. Slavin, *J. Phys. C: Solid State Phys.*, **19**, 7013 (1986).
[^2]: S. Tacchi et al., *Phys. Rev. B*, **100**, 104406 (2019).
[^3]: R. A. Gallardo et al., *Phys. Rev. Applied*, **12**, 034012 (2019).
[^4]: X.-H. Zhou et al., *Phys. Rev. B*, **110**, L020404 (2024).


[SWTpy]:SpinWaveToolkit
[SWTweb]:https://ceitecmagnonics.github.io/SWTweb/
[numpy]:https://numpy.org/
[scipy]:https://scipy.org/
[tqdm]:https://tqdm.github.io/
[Issues]:https://github.com/CEITECmagnonics/SpinWaveToolkit/issues
[docs]:https://ceitecmagnonics.github.io/SpinWaveToolkit/stable/

