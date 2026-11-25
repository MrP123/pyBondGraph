from pyBondGraph import BondGraph, Causality, SourceEffort, Capacitor, Resistor,  OneJunction, ZeroJunction, DAESolution

import sympy as sp
import matplotlib.pyplot as plt

bond_graph = BondGraph()

voltage_source = SourceEffort("U", "U0")
resistor = Resistor("R", "R")
capacitor1 = Capacitor("C1", "C1")
capacitor2 = Capacitor("C2", "C2")

junction1_SeR = OneJunction("J1")
junction0_CC = ZeroJunction("J0_CC")

bond_graph.connect(voltage_source, junction1_SeR, Causality.EFFORT_OUT)
bond_graph.connect(junction1_SeR, resistor, Causality.EFFORT_OUT)
bond_graph.connect(junction1_SeR, junction0_CC, Causality.FLOW_OUT)
bond_graph.connect(junction0_CC, capacitor1, Causality.FLOW_OUT)
bond_graph.connect(junction0_CC, capacitor2, Causality.EFFORT_OUT) # If parallel then not causal anymore --> issue!

bond_graph.plot()
plt.show()

sol = bond_graph.get_solution_equations(allow_dae=True)

print("Matrix E:")
sp.pprint(sol.E)
print("\nMatrix A:")
sp.pprint(sol.A)
print("\nMatrix B:")
sp.pprint(sol.B)

print("\n Constraints: ")
for c in sol.constraints:
    sp.pprint(sp.simplify(c))