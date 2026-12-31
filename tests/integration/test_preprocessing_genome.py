import numpy as np
import pytest
from itoa.preprocessing.genome import CpGReference


def test_strand_context_and_coordinates():
    class Reader:
        def sequence(self,chrom): return 'NACGNTCGNGCGN'
    r=CpGReference.__new__(CpGReference);r.reader=Reader();r._packed={};r.sizes={'chr1':13}
    assert r.valid('chr1',[2,6,10]).tolist()==[True,True,False]
    assert r.valid('chr1',[10],nome_context=False).tolist()==[True]
    with pytest.raises(ValueError):r.valid('chr1',[-1])
    with pytest.raises(ValueError):r.valid('chr1',[1.5])
