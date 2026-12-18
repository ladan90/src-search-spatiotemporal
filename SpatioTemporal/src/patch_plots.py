import sys
p = sys.argv[1]
s = open(p).read()
rep = [
    ('ax.set_ylabel("accuracy  A = |D_v| / |D ∩ Q|")',
     'ax.set_ylabel(r"accuracy $A = |D_v|\\,/\\,|D \\cap Q|$")'),
    ('ax.set_title(f"(a) AR = |D_vTree| / |D_vG|, query size {SIZE_LABEL[size]}")',
     'ax.set_title(rf"(a) $AR = |D_{{v_{{\\mathrm{{Tree}}}}}}|\\,/\\,|D_{{v_{{\\mathcal{{G}}}}}}|$, query size {SIZE_LABEL[size]}")'),
    ('bx.set_title(f"(b) |D ∩ Q| / N, query size {SIZE_LABEL[size]} of the domain")',
     'bx.set_title(rf"(b) $|D \\cap Q|\\,/\\,N$, query size {SIZE_LABEL[size]} of the domain")'),
    ('ax.set_ylabel("mean accuracy ratio AR")', 'ax.set_ylabel(r"mean accuracy ratio $AR$")'),
]
for a, b in rep:
    if a in s:
        s = s.replace(a, b)
    elif b not in s:
        sys.exit("not found: " + a)
open(p, "w").write(s)
print("plots.py labels updated")
