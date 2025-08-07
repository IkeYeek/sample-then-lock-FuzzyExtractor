"""
Simple implementation of a fuzzy extractor as described in "Reusable Fuzzy Extractors for Low-Entropy Distributions" by Canetti et al. (https://doi.org/10.1007/s00145-020-09367-8) (this paper can easily be found for free here: https://eprint.iacr.org/2014/243.pdf).
This is an implementation of the sample-then-lock Fuzzy Extractor.
"""
import os
import random
import hmac
import hashlib
from re import L
from typing import Union
import numpy as np

class Utils:
    """
    Some utility methods, not used in the Fuzzy Extractor construct
    """
    @staticmethod
    def noise(arr: np.ndarray, n: int) -> np.ndarray:
        """
        Flips n bits in arr. Arr must be a np.uint8 array. Bits positions are chosen without replacements
        Args:
            arr, the numpy byte array
            n, the number of bits to flip randomly
        Returns:
            a copy of array with n bits flipped
        """
        if arr.dtype != np.uint8:
            raise ValueError("Input array must be of dtype np.uint8")
        total_bits = arr.size * 8
        if n > total_bits:
            raise ValueError(f"Cannot flip {n} distinct bits in array of size {arr.size} bytes")
        flat = arr.ravel().copy()
        bit_indices = random.sample(range(total_bits), n)
        for bit_index in bit_indices:
            byte_index = bit_index // 8
            bit_in_byte = bit_index % 8
            flat[byte_index] ^= 1 << bit_in_byte
        return flat.reshape(arr.shape)

    @staticmethod
    def hamming(a: np.ndarray, b: np.ndarray) -> int:
        """
        Simple hamming distance between two arrays
        Args:
            a, the first array
            b, the second array
        Returns:
            the hamming distance between a and b
        """
        if a.shape != b.shape:
            raise ValueError("Arrays must have the same shape")
        if a.dtype != np.uint8 or b.dtype != np.uint8:
            raise ValueError("Arrays must be of dtype np.uint8")
        xor = np.bitwise_xor(a, b)
        bitcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        return int(np.sum(bitcount[xor]))

class FuzzyExtractor:
    """
    Simple implementation of the sample-then-lock construct.
    """

    def __init__(self, sec_bits, r_bytes, l_nb, k_bytes) -> None:
        """
        read the paper to understand the parameters and how to set them (4., sample-then-lock).
        """
        self.sec_bits = sec_bits
        self.r_bytes = r_bytes
        self.l_nb = l_nb
        self.k_bytes = k_bytes
        self.k = self.k_bytes*8

    def lock(self, key: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Lock the value `val` under `key`, using HMAC-SHA256 as a PRF, operating on numpy arrays.
        Args:
            key: 1-D numpy array of dtype uint8 containing secret key bytes
            val: 1-D numpy array of dtype uint8 containing plaintext bytes
        Returns:
            nonce: 1-D numpy array of dtype uint8 (16 bytes)
            cipher: 1-D numpy array of dtype uint8, same length as PRF output (32 bytes)
        """
        nonce_bytes = os.urandom(16)
        nonce = np.frombuffer(nonce_bytes, dtype=np.uint8)
        key_bytes = key.tobytes()
        prf_bytes = hmac.new(key_bytes, nonce_bytes, hashlib.sha256).digest()
        prf = np.frombuffer(prf_bytes, dtype=np.uint8)
        padded_val = np.concatenate((val, np.zeros(self.sec_bits, dtype=np.uint8)))
        if prf.size < padded_val.size:
            raise ValueError("PRF output too short for padded message length")
        cipher = prf.copy()
        cipher[:padded_val.size] ^= padded_val
        return nonce, cipher

    def unlock(self, key: np.ndarray, nonce: np.ndarray, cipher: np.ndarray) -> Union[bool, np.ndarray]:
        """
        Unlock the cipher under `key` and `nonce`, using numpy arrays.
        Args:
            key: 1-D numpy array of dtype uint8 containing secret key bytes
            nonce: 1-D numpy array of dtype uint8 (16 bytes)
            cipher: 1-D numpy array of dtype uint8, same length as PRF output
        Returns:
            the value if unlocking worked, else False
        """
        key_bytes = key.tobytes()
        nonce_bytes = nonce.tobytes()
        prf_bytes = hmac.new(key_bytes, nonce_bytes, hashlib.sha256).digest()
        prf = np.frombuffer(prf_bytes, dtype=np.uint8)
        if prf.size < cipher.size:
            raise ValueError("PRF output too short to match cipher length")
        maybe = prf.copy()
        maybe[:cipher.size] ^= cipher
        nz = np.nonzero(maybe)[0]
        last_nz = nz[-1] if nz.size else -1
        trailing = maybe.size - (last_nz + 1)
        if trailing >= self.sec_bits:
            return  maybe[: last_nz + 1]
        return False

    def gen(self, w: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, tuple[np.ndarray]]]]:
        """ 
        Generates a secret and a composition of digital lockers
        Args:
            w: the string used to lock the secret
        Returns:
            (r, p) where p = p_1, ..., p_l. p_i being (locked, helpers)
        """
        r = np.frombuffer(os.urandom(self.r_bytes), dtype=np.uint8)
        bit_locations = range(len(w) * 8)
        p = []
        # for every composed lock
        for _ in range(self.l_nb):
            # we choose k random locations
            j_is = random.sample(bit_locations, self.k)
            # we make a mask for our whole word
            zeros = np.zeros((len(w),), dtype=np.uint8)
            unpacked = np.unpackbits(zeros)
            for j_i in j_is:
                unpacked[j_i] = 1
            mask = np.packbits(unpacked)
            # and now we can simply keep going and save our locked value as well as our helper mask
            v_i = w & mask
            c_i = self.lock(v_i, r)
            p_i = (c_i, mask)
            p.append(p_i)
        return (r, p)

    def rep(self, w_p: np.ndarray, p: list[tuple[np.ndarray, tuple[np.ndarray]]]) -> Union[bool, np.ndarray]:
        """
        Tries to output the "r" from a gen using w_p, supposed close to the w used with gen and the helpers returned by gen
        Args:
            w_p, supposed close to w and p from gen
        Returns:
            r if w is close enough to w_p else False
        """
        for p_i in p:
            c_i, mask = p_i
            v_p_i = w_p & mask
            r_i = self.unlock(v_p_i, c_i[0], c_i[1])
            if not isinstance(r_i, bool):
                return r_i
        return False

if __name__ == "__main__":
    # example usage
    f = FuzzyExtractor(16, 16, 8, 1)
    w = np.frombuffer(os.urandom(16), dtype=np.uint8)
    r, p = f.gen(w)

    w_p = Utils.noise(w, 15)
    rez = f.rep(w_p, p)
    print(f"  w={w}\nw_p={w_p}\n  r={r}", end="\n\n")
    print(f"dis(w, w_p) = {Utils.hamming(w, w_p)}\nrez={rez}\nrez==r={all(rez==r)}")

