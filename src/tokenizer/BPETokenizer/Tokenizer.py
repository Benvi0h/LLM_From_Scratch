import json
from pathlib import Path

from .TokenizerModels import PairLocationNode, LocationDict, CountDict, HeapNode, RankedHeapNode
from .LocationGraph import LocationGraph
from .HeapManip import HeapManip

COMPRESSION_NUMBER = 10
ENCODER_DICT_PATH = Path(__file__).resolve().parent / "encoder_dict.json"
UNKNOWN_TOKEN = "<|unk|>"

class BPETokenizer():

    def __init__(self):
        self.location_graph_service = LocationGraph()
        self.heap_manip_service = HeapManip()
        self.encode_heap_manip_service = EncodeMinHeap()

        self.location_graph : PairLocationNode | None = None
        self.location_dict : LocationDict = LocationDict({})
        self.count_dict : CountDict = CountDict({})
        self.pair_rank_dict : dict[tuple[int, ...], int] = {}
        self.cur_rank : int = 0

        self.heap : list[HeapNode] = []
        self.encode_heap : list[RankedHeapNode] = []

        self.bpe_pair_vocab : dict[tuple[int, ...], int] = {}
        self.decode_bpe_pair_vocab : dict[int, tuple[int, ...]] = {}

        self.encoding_dict : dict[str, int] = self._load_encoding_dict(ENCODER_DICT_PATH)
        self.unk_token_id : int = self.encoding_dict[UNKNOWN_TOKEN]
        self.decoding_dict : dict[int, str] = {v : k for k, v in self.encoding_dict.items()}
        self.next_token : int = len(self.encoding_dict)

        self.merged_pairs : set[tuple[int, ...]] = set()

    def _load_encoding_dict(self, path : Path) -> dict[str, int]:
        with open(path) as f:
            encoding_dict : dict[str, int] = json.load(f)
        if UNKNOWN_TOKEN not in encoding_dict:
            encoding_dict[UNKNOWN_TOKEN] = len(encoding_dict)
        # The GPT-2 byte vocab has no raw space key (it uses 'Ġ'), so
        # mint one to keep spaces from falling back to <|unk|>.
        if " " not in encoding_dict:
            encoding_dict[" "] = len(encoding_dict)
        return encoding_dict

    def pair_rank_counter(self) -> int:
        self.cur_rank += 1
        return self.cur_rank

    def mint_token(self) -> int:
        next_token = self.next_token
        self.next_token += 1
        return next_token

    def initialize_tokenizer_infra_training(self, document : str) -> None:

        encoded_document : list[int] = self.encode(document, is_training = True)
        training_done = False
        self.location_graph = self.location_graph_service.build_location_graph(encoded_document)
        self.location_dict = self.location_graph_service.build_location_dict(self.location_graph, self.location_dict)
        self.count_dict = self.location_graph_service.build_count_dict(self.location_graph, self.count_dict )

        self.heap = self.heap_manip_service.build_max_heap(self.heap, self.count_dict)

        for _ in range(COMPRESSION_NUMBER):
            try:
                max_pair : HeapNode | None = self.heap_manip_service.get_max(self.heap , self.count_dict)

                if max_pair is None:
                    break

                if max_pair.pair not in self.pair_rank_dict:
                    self.pair_rank_dict[max_pair.pair] = self.pair_rank_counter()
                new_token = self.mint_token()

                self.location_graph = self.location_graph_service.merge_token(
                        max_pair.pair,
                        self.count_dict,
                        new_token,
                        self.location_dict,
                        self.location_graph,
                        self.heap,
                        self.heap_manip_service.update_max_heap)

                self.bpe_pair_vocab[max_pair.pair] = new_token
                self.decode_bpe_pair_vocab[new_token] = max_pair.pair

            except Exception as e:
                training_done = False
                raise RuntimeError(f"Something went wrong when encoding training : {e}") from e

        if training_done :
            self.location_graph  = None
            del self.location_dict
            del self.count_dict

            del self.heap
            self.next_token = len(self.encoding_dict)

    def initialize_tokenizer_infra_inference(self, document : list[int]) -> PairLocationNode | None:

        self.location_graph = self.location_graph_service.build_location_graph(document)
        self.location_dict = self.location_graph_service.build_location_dict(self.location_graph, self.location_dict)
        self.count_dict = self.location_graph_service.build_count_dict(self.location_graph, self.count_dict)

        self.merged_pairs.clear()

        self.encode_heap = self.encode_heap_manip_service.build_min_heap(self.pair_rank_dict, self.location_graph)

        while self.encode_heap:

            if self.location_graph is None or (self.location_graph.prev is None and self.location_graph.next is None):
                # A single pair node cannot be merged further: nodes represent
                # pairs, so merging it would discard the remaining tokens.
                break

            max_pair : RankedHeapNode | None = self.encode_heap_manip_service.get_min(self.encode_heap, self.merged_pairs)

            if max_pair is None:
                break


            self.merged_pairs.add(max_pair.pair)

            replace_token = self.bpe_pair_vocab[max_pair.pair]

            self.location_graph = self.location_graph_service.merge_token(
                                    max_pair.pair,
                                    self.count_dict,
                                    replace_token,
                                    self.location_dict,
                                    self.location_graph,
                                    self.encode_heap,
                                    self.encode_heap_manip_service.update_min_heap,
                                    self.pair_rank_dict)

        return self.location_graph


    def encode(self, document : str, is_training : bool) -> list[int]:

        encoded_document : list[int] = [
            self.encoding_dict.get(char, self.unk_token_id)
            for char in document
        ]

        if is_training or len(encoded_document) < 2:
            return encoded_document

        location_graph : PairLocationNode | None = self.initialize_tokenizer_infra_inference(encoded_document)
        temp = location_graph

        final_encoded_document : list[int] = []
        while temp:
            final_encoded_document.append(temp.token[0])

            if temp.next is None:
                final_encoded_document.append(temp.token[1])

            temp = temp.next
        return final_encoded_document

    def decode_token(self, token: int) -> list[int]:
        pair = self.decode_bpe_pair_vocab.get(token)

        if pair is None:
            return [token]

        left, right = pair

        return (
            self.decode_token(left)
            + self.decode_token(right)
        )

    def decode(self, encoded_input : list[int]) -> str:

        decoded_ints : list[int] = []

        for enc_char in encoded_input:
            decoded_ints.extend(self.decode_token(enc_char))

        return ''.join(
            self.decoding_dict.get(token, UNKNOWN_TOKEN)
            for token in decoded_ints
        )


class EncodeMinHeap:

    def min_heapify(self, ranked_nodes_heap : list[RankedHeapNode], idx : int):

        left = idx * 2 + 1
        right = idx * 2 + 2
        min_node = idx

        if left < len(ranked_nodes_heap) and ranked_nodes_heap[left].rank < ranked_nodes_heap[min_node].rank:
            min_node = left
        if right < len(ranked_nodes_heap) and ranked_nodes_heap[right].rank < ranked_nodes_heap[min_node].rank:
            min_node = right

        if min_node != idx:
            ranked_nodes_heap[idx], ranked_nodes_heap[min_node] = ranked_nodes_heap[min_node], ranked_nodes_heap[idx]
            self.min_heapify(ranked_nodes_heap, min_node)

    def build_min_heap(self, ranked_dict : dict[tuple[int, ...], int], location_graph : PairLocationNode | None) -> list[RankedHeapNode]:

        heap : list[RankedHeapNode] = []
        temp = location_graph
        seen_pairs : set[tuple[int, ...]] = set()

        while temp:
            pair = temp.token
            rank = ranked_dict.get(temp.token, None)

            if rank is not None and pair not in seen_pairs :
                heap.append(RankedHeapNode(
                    pair = temp.token,
                    rank = rank
                ))
                seen_pairs.add(pair)

            temp = temp.next

        for i in range((len(heap) // 2) - 1, -1, -1):
            self.min_heapify(heap, i)

        return heap

    def get_min(self, min_heap : list[RankedHeapNode], merged_pairs : set[tuple[int, ...]]) -> RankedHeapNode | None:

        while min_heap:

            min_node = min_heap[0]
            min_token  = min_node.pair
            last = min_heap.pop()

            if min_heap:
                min_heap[0] = last
                self.min_heapify(min_heap, 0)

            if min_token not in merged_pairs:
                return min_node

        return None

    def heap_insert_while(self, new_pair : tuple[int, ...], new_pair_rank : int, heap : list[RankedHeapNode]) -> list[RankedHeapNode]:
        """
        This method is responsible for inserting new ranks after a merge. this is done as a part of the
        lazy deletion strategy. the new nodes are added in as leaves and then
        sifted up to maintain a min heap.

        This is the loop implementation.

        return : the min heap with the new updated ranks.
        """
        new_node = RankedHeapNode(
            pair = tuple(new_pair),
            rank = new_pair_rank
        )

        heap.append(new_node)

        child = len(heap) - 1

        while child > 0:
            parent = (child - 1) // 2

            if heap[child].rank >= heap[parent].rank:
                break
            heap[child], heap[parent] = heap[parent], heap[child]
            child = parent
        return heap

    def update_min_heap(self, heap : list[RankedHeapNode], changed_updated_pairs_set : set[tuple[int, ...]], pair_rank_dict : dict[tuple[int, ...], int]) -> None:
        """
        This is where the new ranks for nodes are added into the
        min heap.

        Return : Nothing. Manipulation Inplace.
        """
        for pair in changed_updated_pairs_set:
            rank = pair_rank_dict.get(pair)

            if rank is not None:
                self.heap_insert_while(pair, rank, heap)
