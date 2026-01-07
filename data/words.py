import random

sort_source = 'words.txt'
read_from = 'data/sorted_words.txt'

with open(read_from) as file:
    words = file.read().split('\n')    

def generate_word(length):
    if length:
        if length > len(words[-1]):
            length = len(words[-1])
        return random.choice(get_x_len_words(length))
    else:
        return random.choice(words)
    
def get_x_len_words(length):
    left = bisect_by_len_left(words, length)
    right = bisect_by_len_right(words, length)

    return words[left:right]

def sort_word_list():
    words = []
    sorted_words = []

    with open(sort_source, 'r') as file:
        words = file.read().split('\n');

    print(words)
    sort_key = lambda s: (len(s), s)
    words.sort(key=sort_key)

    for word in words:
        sorted_words.append(word)

    with open(read_from, 'w') as file:
        for word in sorted_words:
            file.write(word + '\n')

def bisect_by_len_left(a, x, lo=0, hi=None, *, key=None):
    """Return the index where to insert item x in list a, assuming a is sorted.

    The return value i is such that all e in a[:i] have e < x, and all e in
    a[i:] have e >= x.  So if x already appears in the list, a.insert(i, x) will
    insert just before the leftmost x already there.

    Optional args lo (default 0) and hi (default len(a)) bound the
    slice of a to be searched.
    """

    if lo < 0:
        raise ValueError('lo must be non-negative')
    if hi is None:
        hi = len(a)
    # Note, the comparison uses "<" to match the
    # __lt__() logic in list.sort() and in heapq.
    if key is None:
        while lo < hi:
            mid = (lo + hi) // 2
            if len(a[mid]) < x:
                lo = mid + 1
            else:
                hi = mid
    else:
        while lo < hi:
            mid = (lo + hi) // 2
            if key(len(a[mid])) < x:
                lo = mid + 1
            else:
                hi = mid
    return lo

def bisect_by_len_right(a, x, lo=0, hi=None, *, key=None):
    """Return the index where to insert item x in list a, assuming a is sorted.

    The return value i is such that all e in a[:i] have e <= x, and all e in
    a[i:] have e > x.  So if x already appears in the list, a.insert(i, x) will
    insert just after the rightmost x already there.

    Optional args lo (default 0) and hi (default len(a)) bound the
    slice of a to be searched.
    """

    if lo < 0:
        raise ValueError('lo must be non-negative')
    if hi is None:
        hi = len(a)
    # Note, the comparison uses "<" to match the
    # __lt__() logic in list.sort() and in heapq.
    if key is None:
        while lo < hi:
            mid = (lo + hi) // 2
            if x < len(a[mid]):
                hi = mid
            else:
                lo = mid + 1
    else:
        while lo < hi:
            mid = (lo + hi) // 2
            if x < key(len(a[mid])):
                hi = mid
            else:
                lo = mid + 1
    return lo

if __name__ == "__main__":
    sort_word_list()