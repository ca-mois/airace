YÊU CẦU

1. Phần mềm

MATLAB: Phiên bản R2023b trở lên
Python: Anaconda hoặc Miniconda. Không dùng bản Python từ Microsoft Store.

2. Cấu hình 

CHÚ Ý: Bạn nên thực hiện các bước trong phần a tại Anaconda Prompt (tìm trong Start Menu).
Đây là cách an toàn và chắc chắn nhất.
Bạn cũng có thể dùng Terminal của VS Code nếu nó đã được thiết lập để nhận diện conda 

a, Tạo Môi trường trong ANACONDA
- Mở Anaconda Prompt và tạo một môi trường Python 3.11:
conda create -n matlab_env python=3.11

- Kích hoạt Môi trường: 
conda activate matlab_env

- Cài thư viện
pip install stable-baselines3[extra]
pip install gymnasium
pip install pandas
pip install matplotlib

- Cài đặt MATLAB Engine: cd đến thư mục cài đặt MATLAB Engine API 
(Hãy thay R2024a bằng phiên bản của bạn)
cd "C:\Program Files\MATLAB\R2024a\extern\engines\python"
python setup.py install

b, Cấu hình MATLAB
(Bạn phải thay YourUser bằng tên user Windows của bạn).
pyenv('Version', 'C:\Users\YourUser\anaconda3\envs\matlab_env\python.exe')

3. Train
python main_train.py 