from .TokenizerModels import HeapNode, CountDict

class HeapManip():

    def max_heapify(self, heap : list[HeapNode], idx : int) -> None:
        """
        This method redistributes the nodes WRT to the counts of 
        the pairs to find the max heap.
        
        Returns : Nothing. Manipulation Inplace.
        """
        left = (idx * 2) + 1
        right = (idx * 2) + 2

        largest = idx

        if left < len(heap) and heap[left].pair_count > heap[largest].pair_count:
            largest = left

        if right < len(heap) and heap[right].pair_count > heap[largest].pair_count:
            largest = right

        if largest != idx:
            heap[largest], heap[idx] = heap[idx], heap[largest]
            self.max_heapify(heap, largest)
        
    def get_max(self, heap : list[HeapNode], count_dict : CountDict) -> HeapNode | None:
        """
        This method gets the root node of the max heap and heapifies the rest of the 
        tree without the root. Here lazy deletion happends where the count of 
        the head is compared relative to the count dictionary (source of truth), 
        and if it does not match we discard the node. 

        This is where the lazy deletion occurs.

        Returns : The max root node.
        """
        while heap:
            max_node : HeapNode = heap[0]
            actual_count : int = count_dict.count_dict.get(max_node.pair, 0)

            
            if actual_count == max_node.pair_count:
                return max_node
                
            last_node = heap.pop()
            
            if heap:
                heap[0] = last_node
                self.max_heapify(heap, 0)
        
        return None  

    def heap_insert_while(self, new_pair : tuple[int, ...], new_pair_count : int, heap : list[HeapNode]) -> list[HeapNode]:
        """
        This method is responsible for the inserting new counts after merge. this is done as a part of the
        lazy deletion strategy. the new nodes are added in as leaves and then
        sifted up to maintain a max heap.

        This is the loop implementation.

        return : the max heap with the new updated counts.
        """
        new_node = HeapNode(
            pair = tuple(new_pair),
            pair_count = new_pair_count
        )

        heap.append(new_node)

        child = len(heap) - 1

        while child > 0:
            parent = (child - 1) // 2

            if heap[child].pair_count <= heap[parent].pair_count:
                break

            heap[child], heap[parent] = heap[parent], heap[child]
            child = parent

        return heap

    def update_max_heap(self, heap : list[HeapNode], changed_updated_pairs_set : set[tuple[int, ...]], count_dict : CountDict) -> None:
        """
        This is where the new counts for nodes are added into the
        max heap.
        
        Return : Nothing. Manipulation Inplace.
        """
        for pair in changed_updated_pairs_set:
            count = count_dict.count_dict.get(pair, 0)
            if count > 0:
                self.heap_insert_while(pair, count, heap)


    def build_max_heap(self, heap : list[HeapNode], count_dict_i : CountDict) -> list[HeapNode]:
        """
        Builds the initial max heap for documents

        Return : Nothing. Manipulation inplace.
        """
        count_dict : dict[tuple[int, ...], int] = count_dict_i.count_dict
        for pair, count in count_dict.items():
            heap.append(HeapNode(
                pair = pair,
                pair_count = count
            ))
        
        for i in range((len(heap) // 2) - 1, -1, -1):
            self.max_heapify(heap, i)

        return heap
