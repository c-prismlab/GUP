def prepare_batch_factory(device):
    def prepare_batch(batch):
        inputs, labels = batch # 1. 将批次数据解包为输入和标签
        inputs_gpu = [x.to(device) for x in inputs]# 2. 将输入列表中的每个张量移动到指定设备
        labels_gpu = labels.to(device) # 3. 将标签张量移动到指定设备
        return inputs_gpu, labels_gpu# 4. 返回处理后的输入和标签

    return prepare_batch # 5. 返回内部定义的prepare_batch函数


def prepare_batch_factory_recursive(device):
    def prepare_batch_recursive(batch):
        if type(batch) is list or type(batch) is tuple:# 1. 检查batch是否为列表或元组
            return [prepare_batch_recursive(x) for x in batch] # 2. 如果是，递归处理每个元素
        elif type(batch) is dict: # 3. 检查batch是否为字典
            return {k: prepare_batch_recursive(v) for k, v in batch.items()} # 4. 如果是，递归处理每个值，保持键不变
        else:
            return batch.to(device)# 5. 如果不是容器类型，直接将张量移动到设备

    return prepare_batch_recursive # 6. 返回内部定义的prepare_batch_recursive函数
