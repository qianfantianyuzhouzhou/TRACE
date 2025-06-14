import math
import random
from serve_vllm import completion_request

class TreeNode:
    def __init__(self, parent,action,args):
        self.state = ""
        self.action = ""
        self.parent = parent 
        self.depth = parent.depth + 1 if parent else 0
        self.children = {}
        self.is_terminal = False
        self.num_visits = 0
        self.value = 0.0
    def get_state(self):
        return self.state
    def refine_state(self,state):
        self.state = state
    def create_child(self,action,args):
        child = TreeNode(self,action,args)
        if action not in self.children.keys():
            self.children[action] = child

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

        root = TreeNode.__init__(None,None,args)
        self.curnode:TreeNode = root
        self.root:TreeNode = root

    def get_cur_state(self):
        return self.tree_status[self.tree_status_index % len(self.tree_status)]
    
    def step(self):
        self.tree_status_index += 1


def get_next_step(tree: BaseTree, args):
    if tree.get_cur_state() == "select":
        select(tree,args)
    elif tree.get_cur_state() == "expand":
        expand(tree,args)
    tree.step()


# MESSAGE: 接下来的内容都是定制化的，

from 
class LLM_REASONER_TreeNode(TreeNode):
    def __init__(self, parent, args):
        super().__init__(parent, args)
    def get_state(self):
        state_list = []
        curnode = self
        while curnode.parent is not None:
            state_list.append((curnode.action,curnode.state))
            curnode = curnode.parent
        state_list.reverse()
        return state_list

def should_expand(node:TreeNode, args):
    if node.depth >= args.mcts_depth_limit:
        return True
    elif node.is_terminal:
        return True
    else:
        return False

def is_terminal(node:TreeNode):
    return
    # TODO:本函数功能是判断当前生成的节点是否是terminal。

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
    def expand_last_step(node:TreeNode,args):
        
        return 
        # TODO:本函数功能是如果当前节点的深度达到了depth_limit - 1，则直接生成答案。输入为节点和args，输出是一个固定的prompt的list:[请生成剩下的所有过程并输出最终答案] * 1。
    def get_actions(node:TreeNode,args):
        return
        # TODO:本函数功能是为当前节点生成一系列接下来要解决的子问题。输入为节点和args，输出是模型生成的当前子问题。
    def get_state(node:TreeNode,args):
        return
        # TODO:本函数功能是根据当前子问题直接生成答案。输入为节点动作和节点和args，输出是模型生成的当前子问题。
    expand_node = tree.curnode
    if should_expand(expand_node,args):
        prompts = []
    elif expand_node.depth == args.mcts_depth_limit - 1:
        prompts = expand_last_step(expand_node,args)
    else:
        prompts = get_actions(expand_node,args)
    for prompt in prompts:
        expand_node.create_child(prompt,args)
    
    for child in expand_node.children.values():
        state = get_state(child,args)
        child.refine_state(state)
        child.is_terminal = is_terminal(child)

def simulate(tree:BaseTree,args):  # TODO:args增加一个选项是否将rollout后的结果加入到树里面？
    def greedy_policy(node:TreeNode,args):
        return
    # TODO: policy是step式的模拟，要经过多步，每一步都根据预估价值选最大的。
    def fast_rollout(node:TreeNode,args):
        return
    # TODO: fast_rollout是直接生成最终回答，可以直接用expand_last_step里面的。
    def random_policy(node:TreeNode,args):
        return
    # TODO: policy是step式的模拟，要经过多步，每一步都随机选择。
    curnode = tree.curnode
    if args.roll_policy == "greedy_policy":
        best_V = greedy_policy(curnode,args)
    elif args.roll_policy == "random_policy":
        best_V = random_policy(curnode,args)
    elif args.roll_policy == "fast_rollout":
        best_V = fast_rollout(curnode,args)
    
    #TODO:simulate的方式，这个需要定制。


def back_propagate(tree:BaseTree,args):
    return

