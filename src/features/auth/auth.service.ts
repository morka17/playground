import bcrypt from 'bcryptjs';
import jwt from 'jsonwebtoken';
import ms from 'ms';
import createHttpError from 'http-errors';
import prisma from '../../lib/prisma';
import envConfig from '../../config/env.config';
import type {
  RegisterDTO,
  LoginDTO,
  ResetPasswordDTO,
  ChangePasswordDTO,
  ForgotPasswordDTO,
  VerifyEmailDTO,
  RefreshTokenDTO,
  AuthResponse,
  BaseResponse,
  GoogleSignInDTO,
  SendVerificationEmailDTO,
} from './auth.dto';
import { OAuth2Client } from 'google-auth-library';
import { emailQueue } from '../../processors/queues/email.queue';
import { Context } from '../../core/types/context.types';


export class AuthService {

  private static readonly googleClient: OAuth2Client = new OAuth2Client(envConfig.googleClientId);


  private static generateTokens(user: Context["user"]): { accessToken: string; refreshToken: string } {
    const options: jwt.SignOptions = {
      expiresIn: `${envConfig.accessTokenExpiry!}m` as ms.StringValue,
    }

    const accessToken = jwt.sign(
      user!,
      envConfig.jwtSecret!,
      options
    );

    const refreshToken = jwt.sign(
      user!,
      envConfig.jwtSecret!,
      {
        expiresIn: `${envConfig.refreshTokenExpiry}m` as ms.StringValue, // or whatever your refresh token expiry is
      }
    );

    return { accessToken, refreshToken };
  }

  private static async saveRefreshToken(userId: string, token: string): Promise<void> {
    const expiresAt = new Date();
    expiresAt.setMinutes(expiresAt.getMinutes() + parseInt(envConfig.refreshTokenExpiry!));

    await prisma.refreshToken.create({
      data: {
        token,
        userId,
        expiresAt,
      },
    });

    // TODO: SAVE REFRESH TOKEN TO COOKIE 
  }

  private static async verifyGoogleToken(idToken: string): Promise<any> {
    const ticket = await this.googleClient.verifyIdToken({
      idToken,
      audience: envConfig.googleClientId!,
    });
    return ticket.getPayload();
  }

  public static async register(data: RegisterDTO): Promise<BaseResponse<AuthResponse>> {
    const existingUser = await prisma.user.findFirst({
      where: {
        OR: [
          { email: data.email },
          { phone: data?.phone ?? null },
        ],
      },
    });

    if (existingUser) {
      throw {
        success: false,
        message: 'Email or phone number already exists',
        code: 409,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }

    const hashedPassword = await bcrypt.hash(data.password, 12);
   

    const user = await prisma.user.create({
      data: {
        ...data,
        password: hashedPassword,
      },
    });


    //  Send verification email
    await this.sendVerificationEmail({ email: user.email, verificationType: 'email' });
    // ...
    const tokens = this.generateTokens({ userId: user.id, email: user.email, role: user.role, isActive: user.isActive } as Context["user"]);
    await this.saveRefreshToken(user.id, tokens.refreshToken);

    return {
      success: true,
      message: 'User registered successfully. Verification email sent. Please verify your email first',
      timestamp: new Date().toISOString(),
      data: {
        user: {
          id: user.id,
          email: user.email,
          role: user.role,
        },
        tokens,
      }
    };
  }

  public static async login(data: LoginDTO): Promise<BaseResponse<AuthResponse>> {
    const user = await prisma.user.findUnique({
      where: { email: data.email },
    });

    if (!user || !user.password) {
      throw {
        success: false,
        message: 'Invalid credentials',
        code: 401,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }

    const isValidPassword = await bcrypt.compare(data.password, user.password);
    if (!isValidPassword) {
      throw {
        success: false,
        message: 'Invalid credentials',
        code: 401,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }

    if (!user.emailVerified) {
      await this.sendVerificationEmail({ email: user.email, verificationType: 'email' });
      throw {
        success: false,
        message: 'Verification email sent. Please verify your email first',
        code: 403,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }

    if (!user.isActive) {
      throw {
        success: false,
        message: 'Your account has been deactivated',
        code: 403,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }

    const tokens = this.generateTokens({ userId: user.id, email: user.email, role: user.role, isActive: user.isActive } as Context["user"]);
    await this.saveRefreshToken(user.id, tokens.refreshToken);

    // Update last login
    await prisma.user.update({
      where: { id: user.id },
      data: { lastLoginAt: new Date() },
    });

    return {
      success: true,
      message: 'User logged in successfully',
      timestamp: new Date().toISOString(),
      data: {
        user: {
          id: user.id,
          email: user.email,
          role: user.role,
        },
        tokens,
      }
    };
  }

  public static async refreshToken(data: RefreshTokenDTO): Promise<{ accessToken: string }> {
    try {
      const decoded = jwt.verify(data.refreshToken, envConfig.jwtRefreshSecret!) as Context['user'];

      if (!decoded){
        throw {
          success: false,
          message: 'Invalid User',
          code: 401,
          timestamp: new Date().toISOString(),
          errors: []
        }
      }
      const refreshTokenRecord = await prisma.refreshToken.findFirst({
        where: {
          token: data.refreshToken,
          userId: decoded!.userId,
          revokedAt: null,
          expiresAt: { gt: new Date() },
        },
        include: {
          user: true,
        },
      });

      if (!refreshTokenRecord) {
        throw {
          success: false,
          message: 'Invalid refresh token',
          code: 401,
          timestamp: new Date().toISOString(),
          errors: []
        }
      }

      const payload: Context["user"] = {
        userId: refreshTokenRecord.user.id,
        email: refreshTokenRecord.user.email,
        role: refreshTokenRecord.user.role,
        isActive: refreshTokenRecord.user.isActive,
      }

      const accessToken = jwt.sign(payload, envConfig.jwtSecret!, {
        expiresIn: `${envConfig.accessTokenExpiry}m` as ms.StringValue,
      });

      return { accessToken };
    } catch (error) {
      throw {
        success: false,
        message: 'Invalid refresh token',
        code: 401,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }
  }

  public static async verifyEmail(data: VerifyEmailDTO): Promise<void> {
    const user = await prisma.user.findFirst({
      where: {
        email: data.email,
        verificationToken: data.token,
        verificationTokenExpiry: { gt: new Date() },
      },
    });

    if (!user) {
      throw {
        success: false,
        message: 'Invalid or expired verification token',
        code: 400,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }


    await prisma.user.update({
      where: { id: user.id },
      data: {
        emailVerified: true,
        verificationToken: null,
        verificationTokenExpiry: null,
      },
    });
  }

  public static async forgotPassword(data: ForgotPasswordDTO): Promise<BaseResponse<{ resetPasswordExpiry: Date }>> {
    const user = await prisma.user.findUnique({
      where: { email: data.email },
    });

    if (!user) {
      throw {
        success: false,
        message: 'Email not found',
        code: 404,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }



    const response = await this.sendVerificationEmail({ email: user.email, verificationType: 'RESET_PASSWORD' });

    return {
      success: response.success,
      message: response.message,
      timestamp: new Date().toISOString(),
      data: {
        resetPasswordExpiry: (response.data as { resetPasswordExpiry: Date })?.resetPasswordExpiry,
      },
    }
  }

  public static async resetPassword(data: ResetPasswordDTO): Promise<void> {
    try {
      const user = await prisma.user.findFirst({
        where: {
          email: data.email,
          resetPasswordToken: data.token,
          resetPasswordExpiry: { gt: new Date() },
        },
        select: {
          id: true,
          resetPasswordToken: true,
        }
      });

      if (!user) {
        throw {
          success: false,
          message: 'Invalid or expired reset token',
          code: 400,
          timestamp: new Date().toISOString(),
          errors: []
        }
      }

      const hashedPassword = await bcrypt.hash(data.newPassword, 12);
      await prisma.user.update({
        where: { id: user.id },
        data: {
          password: hashedPassword,
          resetPasswordToken: null,
          resetPasswordExpiry: null,
        },
      });

      // Revoke all refresh tokens
      await prisma.refreshToken.updateMany({
        where: { userId: user.id, revokedAt: null },
        data: { revokedAt: new Date() },
      });
    } catch (error) {
      throw {
        success: false,
        message: 'Failed to reset password',
        code: 500,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }
  }

  public static async changePassword(userId: string, data: ChangePasswordDTO): Promise<void> {
    const user = await prisma.user.findUnique({
      where: { id: userId },
    });

    if (!user || !user.password) {
      throw {
        success: false,
        message: 'User not found or invalid authentication method',
        code: 400,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }

    const isValidPassword = await bcrypt.compare(data.oldPassword, user.password);
    if (!isValidPassword) {
      throw {
        success: false,
        message: 'Current password is incorrect',
        code: 401,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }

    const hashedPassword = await bcrypt.hash(data.newPassword, 12);

    await prisma.user.update({
      where: { id: user.id },
      data: { password: hashedPassword },
    });

    // Revoke all refresh tokens
    await prisma.refreshToken.updateMany({
      where: { userId: user.id, revokedAt: null },
      data: { revokedAt: new Date() },
    });
  }

  public static async logout(userId: string, refreshToken: string): Promise<void> {
    await prisma.refreshToken.updateMany({
      where: {
        userId,
        token: refreshToken,
        revokedAt: null,
      },
      data: { revokedAt: new Date() },
    });
  }

  public static async googleSignIn(data: GoogleSignInDTO): Promise<BaseResponse<AuthResponse>> {
    try {
      const payload = await this.verifyGoogleToken(data.idToken);
      const { email, name, picture, email_verified, sub: googleId } = payload;

      if (!email || !email_verified) {
        throw {
          success: false,
          message: 'Google account email not verified',
          code: 400,
          timestamp: new Date().toISOString(),
          errors: []
        }
      }

      // Check if user exists
      let user = await prisma.user.findFirst({
        where: {
          OR: [
            { email },
            { googleId },
          ],
        },
      });

      if (user) {
        // Update existing user with Google info if missing
        if (!user.googleId) {
          user = await prisma.user.update({
            where: { id: user.id },
            data: {
              googleId,
              profilePhotoUrl: picture,
              emailVerified: true, // Google accounts are pre-verified
            },
          });
        }

        // Update last login
        await prisma.user.update({
          where: { id: user.id },
          data: { lastLoginAt: new Date() },
        });
      } else {
        // Create new user
        user = await prisma.user.create({
          data: {
            email,
          
            googleId,
            profilePhotoUrl: picture,
            emailVerified: true,
            isActive: true,
            role: 'USER', // Default role
            // No password needed for Google sign-in
          },
        });
      }

      if (!user.isActive) {
        throw {
          success: false,
          message: 'Your account has been deactivated',
          code: 403,
          timestamp: new Date().toISOString(),
          errors: []
        }
      }

      // Generate tokens
      const tokens = this.generateTokens({
        userId: user.id,
        email: user.email,
        role: user.role,
        isActive: user.isActive,
      } as Context["user"]);

      await this.saveRefreshToken(user.id, tokens.refreshToken);

      return {
        success: true,
        message: 'Google sign-in successful',
        timestamp: new Date().toISOString(),
        data: {
          user: {
            id: user.id,
            email: user.email,
          
            role: user.role,
            // avatar: user.avatar,
          },
          tokens,
        },
      };
    } catch (error) {
      // console.error('Google sign-in error:', error);
      if (error instanceof createHttpError.HttpError) {
        throw error;
      }
      throw {
        success: false,
        message: 'Google sign-in failed',
        code: 400,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }
  }

  public static async sendVerificationEmail(data: SendVerificationEmailDTO): Promise<BaseResponse<{ verificationTokenExpiry: Date } | { resetPasswordExpiry: Date }>> {

    try {
      const user = await prisma.user.findUnique({
        where: { email: data.email },
      });

      if (!user) {
        throw {
          success: false,
          message: 'User not found',
          code: 404,
          timestamp: new Date().toISOString(),
          errors: []
        }
      }

      if (data.verificationType === 'email') {
        const verificationTokenExpiry = new Date(Date.now() + Number(envConfig.verificationTokenExpiry) * 60 * 1000);
        await emailQueue.add('verify-email', {
          to: user.email,
          subject: 'Verify your email address',
          type: 'VERIFY_EMAIL',
          payload: { name: "" },
        });
        return {
          success: true,
          message: 'Verification email queued successfully',
          timestamp: new Date().toISOString(),
          data: {
            verificationTokenExpiry,
          },
        };
      }


      if (data.verificationType === 'RESET_PASSWORD') {
        const resetPasswordExpiry = new Date(Date.now() + Number(envConfig.resetPasswordExpiry) * 60 * 1000);
        await emailQueue.add('reset-password', {
          to: user.email,
          subject: 'Reset your password',
          type: 'RESET_PASSWORD',
          payload: { name: "" },
        });
        return {
          success: true,
          message: 'Reset password email queued successfully',
          timestamp: new Date().toISOString(),
          data: {
            resetPasswordExpiry,
          },
        };
      }


      // [TODO]: Send verification email
      // ... send verification email queue


      return {
        success: false,
        message: 'Failed to send verification email',
        timestamp: new Date().toISOString(),
      }


    } catch (err: any) {
      throw {
        success: false,
        message: 'Failed to send verification email',
        code: 500,
        timestamp: new Date().toISOString(),
        errors: []
      }
    }
  }
} 