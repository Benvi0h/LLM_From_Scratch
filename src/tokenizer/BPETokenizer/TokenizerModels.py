from __future__ import annotations

from dataclasses import dataclass


@dataclass(eq = False)
class PairLocationNode:
    token : tuple[int, ...] 
    prev :  PairLocationNode | None = None
    next :  PairLocationNode | None = None

@dataclass
class LocationDict:
    location_dict : dict[tuple[int, ...], list[PairLocationNode | None]]

@dataclass
class CountDict:
    count_dict : dict[tuple[int, ...], int]

@dataclass
class NodeReplacementInfo:
    old_prev_pair : tuple[int, ...] | None 
    old_deleted_pair : tuple[int, ...] | None
    old_next_pair : tuple[int, ...] | None
    new_pair_1 : tuple[int, ...] | None
    new_pair_2 : tuple[int, ...] | None
    prev_node : PairLocationNode | None
    next_node : PairLocationNode | None
    new_root : PairLocationNode | None

@dataclass(frozen = True)
class HeapNode:
    pair : tuple[int, ...]
    pair_count : int

@dataclass(frozen = True)
class RankedHeapNode():
    pair : tuple[int, ...]
    rank : int
