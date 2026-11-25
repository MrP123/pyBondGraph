from pyBondGraph import BondGraph, SourceEffort, Inductor, Resistor,  OneJunction, ZeroJunction, Causality

import sympy as sp
import matplotlib.pyplot as plt

bond_graph = BondGraph()

voltage_source = SourceEffort("U", "U0")
resistor1 = Resistor("R1", "R1")
resistor2 = Resistor("R2", "R2")
resistor3 = Resistor("R3", "R3")
inductor = Inductor("I", "L")

junction0_RL = ZeroJunction("J0_RL")
junction0_RR = ZeroJunction("J0_RR")
junction1 = OneJunction("J1")

bond_graph.connect(voltage_source, junction0_RL, Causality.EFFORT_OUT)
bond_graph.connect(junction0_RL, inductor, Causality.EFFORT_OUT)
bond_graph.connect(junction0_RL, junction1, Causality.EFFORT_OUT)
bond_graph.connect(junction1, resistor1, Causality.FLOW_OUT)
bond_graph.connect(junction1, junction0_RR, Causality.EFFORT_OUT)
bond_graph.connect(junction0_RR, resistor2, Causality.EFFORT_OUT)
bond_graph.connect(junction0_RR, resistor3, Causality.EFFORT_OUT)

bond_graph.plot()
plt.show()

A, B, C, D, x, n_states, n_inputs, n_outputs = bond_graph.get_state_space()

# Print results
print("Matrix A:")
sp.pprint(A)
print("\nMatrix B:")
sp.pprint(B)
print("\nMatrix C:")
sp.pprint(C)
print("\nMatrix D:")
sp.pprint(D)