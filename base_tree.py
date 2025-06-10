import math
import random

class TreeNode:
    def __init__(self, parent, args):
        self.parent = parent 
        self.depth = parent.depth + 1 if parent else 0
        self.children = {}
        self.is_terminal = False
        self.num_visits = 0
        self.value = 0.0

class BaseTree:
    def __init__(self, tree_id, question, gt_ans, gt_cot ,args):
        self.tree_id = tree_id
        self.question = question
        self.gt_ans = gt_ans
        self.gt_cot = gt_cot
        
        self.tree_status = []
        self.tree_status_index = 0
        self.tree_status.append("select")
        self.tree_status.append("expand")
        self.tree_status.append("simulate")
        self.tree_status.append("back_propagate")

        root = TreeNode.__init__(None)
        self.curnode = root
        self.root = root

    def get_cur_state(self):
        return self.tree_status[self.tree_status_index % len(self.tree_status)]
    
    def step(self):
        self.tree_status_index += 1


def get_next_step(tree: BaseTree, args):
    prompt_get = None
    while prompt_get == None:
        if tree.get_cur_state() == "select":
            select(tree,args)
        elif tree.get_cur_state() == "expand":
            expand(tree,args)
        tree.step()
        
def select(tree:BaseTree,args):
    is_depth_limit = False if args.mcts_depth_limit <= 0 else True
    depth_limit = args.mcts_depth_limit    
    tree.curnode = tree.root
    
    def is_select_terminal(curnode:TreeNode):
        if is_depth_limit and curnode.depth >= depth_limit:
            return True
        elif curnode.is_terminal:
            return True
        elif len(curnode.children) == 0:
            return True
        return False
    
    def uct_select(curnode:TreeNode, args):
        best_value = 0
        best_node = []
        for child in curnode.children.values():
            if child.num_visits > 0:
                node_value = child.value + args.explore_constant * math.sqrt(2 * math.log(curnode.num_visits) / child.num_visits)
            elif child.num_visits == 0 and args.uct_type == "inf":
                node_value = child.value + args.uct_inf
            elif child.num_visits == 0 and args.uct_type == "sqrt_parent":
                node_value = child.value + args.explore_constant * math.sqrt(2 * math.log(curnode.num_visits))
            
            if node_value > best_value:
                best_node = [child]
                best_value = node_value
            elif node_value == best_value:
                best_node.append(child)
            return random.choice(best_node)
        
    while not is_select_terminal(tree.curnode):
        tree.curnode = uct_select(tree.curnode, args)

def expand(tree:BaseTree,args):
    