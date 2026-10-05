from .TokenizerModels import PairLocationNode, LocationDict, CountDict, NodeReplacementInfo, HeapNode, RankedHeapNode
from collections.abc import Callable

HeapUpdateContext = CountDict | dict[tuple[int, ...], int]

HeapUpdate = Callable[
    [
        list[HeapNode] | list[RankedHeapNode],
        set[tuple[int, ...]],
        HeapUpdateContext
    ],
    None
]

class LocationGraph():

    def build_location_graph(self, input_document : list[int]) -> PairLocationNode | None:
        """
        This method builds the location graph by making nodes out of each
        consecutive pair in the document and joining them in a doubly
        linked list.

            Example :
            Text : Hello
            Embedding : [1,2,3,4,5]
            Pairs : [1,2] -> [2,3] -> [3,4] -> [4,5]

        Returns : The root node of the linked list.
        """

        if len(input_document) < 2:
            return None

        root = PairLocationNode(
            token=(input_document[0], input_document[1])
        )

        temp : PairLocationNode = root

        for current, succeeding in zip(input_document[1:-1], input_document[2:]):
            node = PairLocationNode(token=(current, succeeding))
            temp.next = node
            node.prev = temp
            temp = node

        return root
    
    
         
    def build_location_dict(self, root : PairLocationNode | None, location_dict : LocationDict) -> LocationDict :
        """
        This builds a node -> location relation dictionary that maintains the
        locations of a token in the location linked list. The locations are
        indicated, or accessed by the references of the nodes being stored.

        Returns : The dictionary the contains the positions of the nodes 
        in the linked list.

        """
        location_dict.location_dict.clear()
        temp : PairLocationNode | None = root
        loc_dict = location_dict.location_dict

        while temp:
            pair = temp.token
            if pair in loc_dict:
                loc_dict[pair].append(temp)
            else:
                loc_dict[pair] = [temp]
            temp = temp.next

        location_dict.location_dict = loc_dict
        
        return location_dict


    def build_count_dict(self, location_graph : PairLocationNode | None, count_dict : CountDict) -> CountDict:
        """
        This method builds a count dictionary that keeps track of
        the frequency of a token occuring in the document by 
        parsing the linked list from start to finish.

        Returns : The frequency dictionary.
        """
        
        count_dict.count_dict.clear()
        while location_graph:
            count_dict.count_dict[location_graph.token] = 1 + count_dict.count_dict.get(location_graph.token, 0)
            location_graph = location_graph.next
        
        return count_dict



    def update_location_dict(self, 
        old_prev_pair : tuple[int, ...] | None,
        old_deleted_pair : tuple[int, ...] | None,
        old_next_pair : tuple[int, ...] | None,
        new_pair_1 : tuple[int, ...] | None,
        new_pair_2 : tuple[int, ...] | None,
        prev_node : PairLocationNode | None,
        next_node : PairLocationNode | None,
        deleted_node : PairLocationNode | None,
        location_dict : LocationDict
    ) -> None:
        """
        This method updates the location dictionary when a pair is merged,
        It removes the old pairs that included the deleted node's. 
        Example :
            Graph : AB -> BC -> CD
            Merged_Graph : AX -> X -> XD
        So In the above example we would have to remove the prev, next and 
        the node being merged, and add into the location dict the new merged
        token (X) and the new pairs (AX, XD).

        Returns : Nothing, manipulation inplace.
            
        """

        loc_dict = location_dict.location_dict

        if old_prev_pair is not None:
            loc_dict[old_prev_pair].remove(prev_node)
            if not loc_dict[old_prev_pair]:
                del loc_dict[old_prev_pair]

        if old_deleted_pair is not None:
            loc_dict[old_deleted_pair].remove(deleted_node)
            if not loc_dict[old_deleted_pair]:
                del loc_dict[old_deleted_pair]

        if old_next_pair is not None:
            loc_dict[old_next_pair].remove(next_node)
            if not loc_dict[old_next_pair]:
                del loc_dict[old_next_pair]

        if new_pair_1 is not None:
            loc_dict.setdefault(new_pair_1, []).append(prev_node)
            
        if new_pair_2 is not None:
            loc_dict.setdefault(new_pair_2, []).append(next_node)    
            

    def update_counts (self, 
        old_prev_pair : tuple[int, ...] | None,
        old_deleted_pair : tuple[int, ...] | None,
        old_next_pair : tuple[int, ...] | None,
        new_pair_1 : tuple[int, ...] | None,
        new_pair_2 : tuple[int, ...] | None,
        changed_pair_counts_set : set[tuple[int, ...]],
        count_dict : CountDict
    ) -> None:
        
        """
        This method updates the count dictionary and records the 
        pairs whose counts changed to optimize the max heap count 
        update. It follows the same principle as the update location
        dict, but with the counts.
        
        Returns : Nothing, manipulation inplace.
        """

        count_dict_ = count_dict.count_dict
        
        if old_prev_pair is not None:
            assert count_dict_[old_prev_pair] > 0 
            count_dict_[old_prev_pair] -= 1
            changed_pair_counts_set.add(old_prev_pair)
            
        if old_deleted_pair is not None:
            assert count_dict_[old_deleted_pair] > 0 
            count_dict_[old_deleted_pair] -= 1
            changed_pair_counts_set.add(old_deleted_pair)
        
        if old_next_pair is not None:
            assert count_dict_[old_next_pair] > 0 
            count_dict_[old_next_pair] -= 1
            changed_pair_counts_set.add(old_next_pair)
            
        if new_pair_1 is not None:
            count_dict_[new_pair_1] = (
                count_dict_.get(new_pair_1, 0) + 1
            )
            changed_pair_counts_set.add(new_pair_1)

        if new_pair_2 is not None:
            count_dict_[new_pair_2] = (
                count_dict_.get(new_pair_2, 0) + 1
            )
            changed_pair_counts_set.add(new_pair_2)
        
        
    def remove_and_replace_node(self, 
        node : PairLocationNode | None,
        new_token : int,
    ) -> NodeReplacementInfo:
        """
        This method removes the max node, and replaces it with the
        new merged token. Then updates the previous and next node's
        pairs. Its mechanism is the same as adding a new node in a 
        linked list, whist updating the data inside it.

        Returns : Information of all the replacements and additions
        of the nodes in the location graph, Along with the root.
        """

        prev_node : PairLocationNode | None = node.prev if node else None
        next_node : PairLocationNode | None = node.next if node else None

        old_prev_pair : tuple[int, ...] | None = (
            prev_node.token
            if prev_node is not None
            else None
        )

        old_deleted_pair : tuple[int, ...] | None = node.token if node else None 

        old_next_pair : tuple[int, ...] | None = (
            next_node.token
            if next_node is not None
            else None
        )

        new_pair_1 : tuple[int, ...] | None = None
        new_pair_2 : tuple[int, ...] | None = None

        if prev_node is not None and prev_node.token:
            new_pair_1 = (
                prev_node.token[0],
                new_token,
            )

        if next_node is not None and next_node.token:
            new_pair_2 = (
                new_token,
                next_node.token[1],
            )

        if prev_node is not None:
            prev_node.next = next_node

        if next_node is not None:
            next_node.prev = prev_node

        if prev_node is not None and new_pair_1 is not None:
            prev_node.token = new_pair_1

        if next_node is not None and new_pair_2 is not None:
            next_node.token = new_pair_2

        new_root = node
        if node and node.prev is None:
            new_root = node.next 
        
        if node is not None:
            node.prev = None
            node.next = None

        return NodeReplacementInfo(
            old_prev_pair = old_prev_pair, 
            old_deleted_pair = old_deleted_pair,
            old_next_pair = old_next_pair,
            new_pair_1 = new_pair_1,
            new_pair_2 = new_pair_2,
            prev_node = prev_node,
            next_node = next_node,
            new_root = new_root
        )

    def dedupe_nodes_list(self, 
        node_list : list[PairLocationNode], 
        max_pair : tuple[int, ...],
    ) -> list[PairLocationNode]:

        """
        This method removes duplicates of the max node's locations where the
        pairs repeat themselves, so that merge can be done well for consecutive
        letters.

        Example :
        Text : AAAAAB
        Graph : AA (Fine) -> AA (problem) -> AA (problem) -> AA (Fine) -> AB
        Valid Merge : X -> X -> XB
        
        So we remove the problematic pair nodes and during replace they are
        orphaned automatically.

        Return : The filtered node list.

        """

        selected : list[PairLocationNode] = []
        prev : PairLocationNode | None = None

        for node in node_list:
            if node and node.token != max_pair:
                continue

            if prev is not None and node is prev.next:
                continue

            selected.append(node)
            prev = node

        return selected       

                
    def merge_token(self, 
                    max_pair : tuple[int, ...], 
                    count_dict : CountDict, 
                    new_token : int, 
                    location_dict : LocationDict,
                    location_graph : PairLocationNode | None,
                    heap : list[HeapNode] | list[RankedHeapNode],
                    update_heap : HeapUpdate,
                    pair_ranked_dict : dict[tuple[int, ...], int] | None = None):

        """
        This method performs the merge of the max pair with a new token. Once the node
        is replaced, the locations and counts are updated. 
        The max token is retrieved from the max heap and the same heap is updated after the
        whole merge using the count dictionary. This is to prevent updates after 
        every node merge in the location graph.

        Returns : The updated location graph.
        """

        locations : list[PairLocationNode | None] = location_dict.location_dict.get(max_pair, []).copy()
        deduped_locations = self.dedupe_nodes_list(locations, max_pair)
        changed_updated_pairs_set : set[tuple[int, ...]]= set()

        for node in deduped_locations:

            if node is None or node.token != max_pair:
                # Node was mutated or orphaned by an earlier merge in this loop.
                continue

            node_replacement_info : NodeReplacementInfo = self.remove_and_replace_node(
                node,
                new_token,
            )
            
            self.update_counts(
                node_replacement_info.old_prev_pair,
                node_replacement_info.old_deleted_pair,
                node_replacement_info.old_next_pair,
                node_replacement_info.new_pair_1,
                node_replacement_info.new_pair_2,
                changed_updated_pairs_set,
                count_dict
            )

            self.update_location_dict(
                node_replacement_info.old_prev_pair,
                node_replacement_info.old_deleted_pair,
                node_replacement_info.old_next_pair,
                node_replacement_info.new_pair_1,
                node_replacement_info.new_pair_2,
                node_replacement_info.prev_node,
                node_replacement_info.next_node,
                node,
                location_dict
            )
        
            if node_replacement_info.prev_node is None:
                location_graph  = node_replacement_info.new_root 

        if pair_ranked_dict is not None:
            update_heap(heap, changed_updated_pairs_set,  pair_ranked_dict)
        else:
            update_heap(heap, changed_updated_pairs_set,  count_dict)

        return location_graph 
