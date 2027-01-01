import sys
import json
import numpy as np
from dcommon import *
from kinks import *

mesh = sys.argv[1]
ll, *_ = dbuild(mesh, True)
arm = mesh + "_smooth" + ("" if mesh == "RTU" else LABEL) + SUFFIX
switch(build.a if mesh == "RTU" else dbuild.a)
R = json.load(open(f"chain_{arm}_0.json"))["runs"][-1]
z = jnp.asarray(R["z"])
u = jax.nn.sigmoid(z)
print(
    "KINK",
    KLABEL,
    mesh,
    "%.4f" % float(ll(u)),
    "default lp minus prior %.4f"
    % (R["lp"] - float(jnp.sum(jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z)))),
    flush=True,
)
