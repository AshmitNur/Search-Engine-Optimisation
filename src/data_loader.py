import numpy as np
import scipy.sparse as sp

def load_mslr_data(file_path, limit=None):
    """
    Loads MSLR-WEB10K dataset from a file manually to handle qid.
    
    Args:
        file_path (str): Path to the dataset file (e.g., train.txt)
        limit (int, optional): Max number of lines to load.
        
    Returns:
        X (scipy.sparse.csr_matrix): Feature matrix
        y (numpy.ndarray): Labels
        qids (numpy.ndarray): Query IDs
    """
    labels = []
    qids = []
    data = []
    row_ind = []
    col_ind = []
    
    row_count = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if limit and row_count >= limit:
                break
            tokens = line.strip().split()
            if not tokens:
                continue
            
            # Label
            labels.append(float(tokens[0]))
            
            # Query ID
            # content is usually qid:xxx
            qid_token = tokens[1]
            if qid_token.startswith('qid:'):
                qid = int(qid_token.split(':')[1])
                qids.append(qid)
            else:
                # Should not happen in standard MSLR, but handle generally
                qids.append(-1)
            
            # Features
            for token in tokens[2:]:
                if ':' not in token:
                    continue # likely info comment start #
                
                parts = token.split(':')
                if len(parts) != 2:
                    continue
                
                try:
                    feat_idx = int(parts[0])
                    feat_val = float(parts[1])
                    
                    row_ind.append(row_count)
                    col_ind.append(feat_idx) # MSLR features are 1-based, we might want 0-based?
                    # usually svmlight is 1-based for sparse, but let's keep it as is or correct it.
                    # LightGBM handles sparse input.
                    data.append(feat_val)
                except ValueError:
                    pass
            
            row_count += 1
            
    # Create sparse matrix
    # Features in MSLR-WEB10K are 1-indexed, max feature id is 136.
    # We can shift to 0-indexed or just accommodate the size.
    # Let's accommodate size.
    X = sp.csr_matrix((data, (row_ind, col_ind)), shape=(row_count, 137))
    
    # We might want to slice off column 0 if it's empty to make it 0-135 0-indexed
    # But leaving it sparse at 137 columns is fine.
    
    return X, np.array(labels), np.array(qids)

def get_group_sizes(qids):
    """
    Calculates the group sizes (number of documents per query) from qids.
    Assumes qids are sorted/grouped together.
    
    Args:
        qids (numpy.ndarray): Array of query IDs.
        
    Returns:
        group (numpy.ndarray): Array of group sizes.
    """
    _, unique_counts = np.unique(qids, return_counts=True)
    # np.unique sorts the unique values, which might scramble the order if the input wasn't sorted 
    # but MSLR data usually groups qids together.
    # However, np.unique(return_counts=True) returns counts sorted by unique value.
    # We need counts in order of appearance if we want to match correct blocks, 
    # OR we assume the input is sorted by qid (which MSLR `train.txt` is).
    # BUT `np.unique` returns sorted unique elements. If the file has qid:1, then qid:2... fine.
    # If the file refers to qids in random order but grouped, `np.unique` might mismap if we just take counts.
    
    # Safer way:
    # use run-length encoding style
    if len(qids) == 0:
        return np.array([])
        
    group_sizes = []
    current_qid = qids[0]
    current_count = 0
    
    for qid in qids:
        if qid == current_qid:
            current_count += 1
        else:
            group_sizes.append(current_count)
            current_qid = qid
            current_count = 1
    group_sizes.append(current_count) # append last
    
    return np.array(group_sizes)
