"""Exact cytosine-context checks against a supplied two-bit reference."""
import numpy as np


class CpGReference:
    def __init__(self, path):
        import py2bit
        self.reader=py2bit.open(str(path)); self._packed={};self.sizes=self.reader.chroms()

    def valid(self, chrom, positions, *, nome_context=True):
        key=(chrom,nome_context)
        if chrom not in self.sizes: raise ValueError(f'Unknown reference chromosome {chrom}')
        if key not in self._packed:
            sequence=np.frombuffer(self.reader.sequence(chrom).upper().encode('ascii'),dtype=np.uint8)
            previous,center,following=sequence[:-2],sequence[1:-1],sequence[2:]
            if nome_context:
                valid=((previous==65)|(previous==84))&(center==67)&(following==71)
                valid|=(previous==67)&(center==71)&((following==65)|(following==84))
            else: valid=((center==67)&(following==71))|((previous==67)&(center==71))
            mask=np.zeros(len(sequence),dtype=bool);mask[1:-1]=valid
            self._packed[key]=np.packbits(mask,bitorder='little')
        raw=np.asarray(positions)
        if not np.isfinite(raw).all() or np.any(raw%1!=0): raise ValueError('Coordinates must be finite integers')
        pos=raw.astype('int64')
        if np.any((pos<0)|(pos>=self.sizes[chrom])): raise ValueError('Coordinate outside reference')
        return ((self._packed[key][pos//8]>>(pos%8))&1).astype(bool)

    def close(self): self.reader.close()
