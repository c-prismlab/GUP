# 1. 定义一个名为Dict的类，继承自Python内置的dict类
class Dict(dict):
    # 2. 重写__getattr__方法，当访问不存在的属性时调用
    def __getattr__(self, key):
        return self.__getitem__(key)# 3. 将属性访问转换为字典键访问

    # 4. 重写__setattr__方法，当设置属性时调用
    def __setattr__(self, key, val):
        return self.__setitem__(key, val) # 5. 将属性设置转换为字典键值设置

    # 6. 重写__setitem__方法，当设置字典项时调用
    def __setitem__(self, key, val):
        # 7. 检查要设置的值是否为字典类型
        if type(val) is dict:
            val = Dict(val)# 8. 如果是字典，将其转换为Dict实例（实现嵌套字典的自动转换）
        super().__setitem__(key, val)# 9. 调用父类的__setitem__方法设置键值对

    # 10. 重写__str__方法，定义对象的字符串表示形式
    def __str__(self):
        import re# 11. 导入re模块用于正则表达式操作

        _str = '' # 12. 初始化空字符串用于构建输出
        # 13. 遍历排序后的字典项（按键排序）
        for key, val in sorted(self.items()):
            if type(key) is not str:
                continue# 14. 跳过非字符串键
            val_str = str(val)# 15. 将值转换为字符串
            # 16. 如果值的字符串表示超过80个字符
            if len(val_str) > 80:
                val_str = re.sub(r'\s+', ' ', val_str.strip())[:60]# 17. 去除首尾空白，将连续空白替换为单个空格，并截取前60个字符
                val_str = f'"{val_str}..."'# 18. 添加引号和省略号表示截断
            _str += f"{key}: {val_str}\n"
            # 19. 将键值对格式化为字符串并添加到结果中
        return _str# 20. 返回格式化后的字符串
