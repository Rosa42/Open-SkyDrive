# 正式版来宾的快照复位检查

[固定版 VMwareProvider](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/desktop_env/providers/vmware/provider.py#L30-L45) 默认派发命令后直接返回。[恢复和停止](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/desktop_env/providers/vmware/provider.py#L93-L105)仅固定等待三秒。[DesktopEnv.reset](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/desktop_env/desktop_env.py#L369-L393) 随后会配置任务。单题循环在配置后等 60 秒无法补救配置过早的问题。

## 实验约束

* 只接受显式绝对路径的独占 VMX 和一个命名快照。限 Workstation、Ubuntu、无界面、英文 vmrun 清单、私有 IPv4、复位后处于非运行状态的来宾。其他实例或目标实例已在运行时拒绝接管。上层要独占此环境，保证路径和文件身份，禁止共享、自动启动、并发访问和宿主机密挂载。列表观察无法防止外部进程在检查间隙替换同一路径的实例。
* 每条命令都通过调用方注入的同步执行器，参数为不可变 argv 元组和关键字 timeout。执行器必须只使用已核验的绝对路径工具，禁用 shell，监督进程和硬超时，返回含原 argv、整数退出码、已解码 stdout 的完成回执。组件不提供执行器或真实启动入口。超时、迟到回执、非零退出、状态矛盾、错误顺序均中断本次会话。后续不自动重放或停止身份不明的实例。上层单独核验残留和清理，未确认清理不得承认成绩。
* 首次启动前检查没有运行实例、快照名唯一，等待恢复成功，确认没有运行实例才启动。启动后清单只允许目标路径。取址再次核对，禁止快照写入。后续复位先确认当前实例，等待停止和空清单，再做恢复。启动、复位与停止的回执互不替代。没有任务信息进入组件。单工作进程一次只允许一个生命周期调用。
* [上游构造器](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/desktop_env/desktop_env.py#L159-L193)在构造时已启动来宾，因此只在受信进程内复制构造函数的全局名字表，用局部工厂绑定检查器。原模块、基类和其他环境保持原样。显式 VMX 路径且复位返回原路径，不需要 manager 分配或迁移来宾。保留上游构造时的首次启动和 reset 时的再次复位，二者分别核验。
* 离线测试只使用模拟构造器、执行器、时钟和清单。覆盖超过三秒才成功、非零、超时、错误及重复快照、外来实例、清理不明、乱序和回执不符。没有在 VMware 上实测。该组件只检查生命周期时序，仍须由上层确认来宾内的基线标志、服务就绪、工作进程时限及最终清理。

## 受信调用方示意

下列名字由外层准备。真实使用前须核验固定版代码及专用镜像，独立进程先清除 OSWORLD_VM_SECRET_MOUNTS。执行器负责将 argv 首项 vmrun 映射到已验证的二进制并返回保留原始请求标识的回执。

~~~python
from checked_vmware import CheckedVMware, make_environment

def prepare(DesktopEnv, vmx, snapshot, checked_runner, private_cache):
    provider = CheckedVMware(vmx, snapshot, checked_runner, timeout=120)
    return make_environment(DesktopEnv, provider, cache_dir=private_cache)
~~~

单题时直接用 `checked_episode(DesktopEnv, provider, config, decide, cache_dir=private_cache)`。它将环境交给 [episode](verified_adapter.py)，用完调用环境的 close，复核已停止的回执与清单。构造失败、关闭失败、未实际关闭和结束后残留都不得承认分数。保留失败阶段和尝试步数，禁止向不确定的实例补发。这里只能证明执行器报告成功及观察到的运行清单符合约束。任务定义固定、权限隔离、终态评分和跨题无污染仍需分别验收。
